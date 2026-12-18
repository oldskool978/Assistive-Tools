#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import difflib
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import stat
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

if os.name == "nt":
    import msvcrt
else:
    import fcntl
    import select
    import termios
    import tty

MANIFEST_VERSION = 1
DEFAULT_SOFT_LINE_LIMIT = 1000
DEFAULT_HARD_LINE_LIMIT = 1500

VAULT_DIRNAME = ".vault"
SHARDS_SUBDIR = "shards"
SNAPSHOTS_SUBDIR = "snapshots"
MANIFEST_FILENAME = "manifest.json"
LOCK_FILENAME = ".lock"

SHARD_RE = re.compile(r"^(?P<stem>.+)\.part(?P<index>[1-9][0-9]*)(?P<ext>\.[^.]+)$")
MALFORMED_SHARD_RE = re.compile(r"^(?P<stem>.+)\.part(?P<index>0[0-9]*)(?P<ext>\.[^.]+)$")
ENCODING_COOKIE_RE = re.compile(rb"^[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)")
CSS_CHARSET_RE = re.compile(rb'^[ \t]*@charset\s+"[^"]+"\s*;[ \t]*\r?\n')
ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

SELF_PATH = Path(__file__).resolve()

DEFAULT_IGNORED_DIRS = frozenset({
    VAULT_DIRNAME,
    ".git",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    ".venv",
    "venv",
    "toolchain",
    ".forge_cache",
})

C_LIKE_EXTS = frozenset({".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".m", ".mm"})
SLASH_COMMENT_EXTS = frozenset({
    ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".go", ".rs", ".java", ".cs", ".swift", ".kt", ".kts", ".zig", ".dart",
})
PY_EXTS = frozenset({".py", ".pyi"})
HASH_COMMENT_EXTS = frozenset({".sh", ".bash", ".zsh", ".rb", ".pl", ".yaml", ".yml", ".toml", ".mk"})
CSS_EXTS = frozenset({".css", ".scss", ".less"})
DASH_COMMENT_EXTS = frozenset({".sql", ".lua"})

SGR_RESET = "\x1b[0m"
SGR_BOLD = "\x1b[1m"
SGR_DIM = "\x1b[2m"
SGR_CYAN = "\x1b[36m"
SGR_BRIGHT_CYAN = "\x1b[96m"
SGR_GREEN = "\x1b[92m"
SGR_YELLOW = "\x1b[93m"
SGR_RED = "\x1b[91m"
SGR_MAGENTA = "\x1b[95m"
SGR_WHITE = "\x1b[97m"
SGR_BG_CURSOR = "\x1b[48;5;237m"
SGR_BG_HEADER = "\x1b[48;5;24m"
SGR_BG_KPI = "\x1b[48;5;235m"
SGR_BG_FOOTER = "\x1b[48;5;235m"
SGR_BG_MODAL = "\x1b[48;5;234m"


class VaultError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def count_lines(data: bytes) -> int:
    return len(data.splitlines())


def posix_rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def snapshot_key(target_rel: str) -> str:
    digest = hashlib.sha256(target_rel.encode("utf-8")).hexdigest()[:12]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", target_rel)
    return f"{safe}__{digest}"


def validate_relpath(rel: str) -> str:
    if not rel or rel.startswith("/") or rel.startswith("\\"):
        raise VaultError(f"Invalid non-relative path: {rel!r}")
    if any(ch in rel for ch in ('"', "\n", "\r", "\x00")):
        raise VaultError(f"Illegal control or quote character in path: {rel!r}")
    norm = rel.replace("\\", "/")
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise VaultError(f"Path traversal or empty segment rejected: {rel!r}")
    return norm


def confine_path(root: Path, candidate: Path) -> Path:
    root_resolved = root.resolve()
    cand_resolved = candidate.resolve()
    try:
        cand_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise VaultError(f"Path escapes repository root: {candidate}") from exc
    return cand_resolved


def assert_not_self(path: Path) -> None:
    if path.resolve() == SELF_PATH:
        raise VaultError(f"Refusing to manage stitch executable itself: {path}")


def normalize_shard_bytes(raw: bytes, label: str, allow_empty: bool = False) -> bytes:
    if b"\x00" in raw:
        raise VaultError(f"Binary NUL byte rejected in text shard: {label}")
    body = raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    try:
        body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VaultError(f"Invalid UTF-8 in shard {label}: {exc}") from exc
    normalized = body.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if not allow_empty and len(normalized) == 0:
        raise VaultError(f"Empty shard rejected: {label}")
    return normalized


def make_writable(path: Path, executable: bool = False) -> None:
    if not path.exists():
        return
    if os.name == "nt":
        mode = path.stat().st_mode
        os.chmod(path, mode | stat.S_IWRITE | stat.S_IREAD)
        return
    os.chmod(path, 0o755 if executable else 0o644)


def make_readonly(path: Path, executable: bool = False) -> None:
    if not path.exists():
        return
    if os.name == "nt":
        mode = path.stat().st_mode
        os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        return
    os.chmod(path, 0o555 if executable else 0o444)


def safe_unlink(path: Path) -> None:
    if path.exists() or path.is_symlink():
        if not path.is_symlink():
            make_writable(path)
        path.unlink()


def safe_rmtree(path: Path) -> None:
    if not path.exists():
        return
    for dirpath, _, filenames in os.walk(path):
        for filename in filenames:
            make_writable(Path(dirpath) / filename)
    shutil.rmtree(path)


def prune_empty_dirs(base: Path) -> None:
    if not base.exists():
        return
    for dirpath, _, _ in os.walk(base, topdown=False):
        current = Path(dirpath)
        if current == base:
            continue
        try:
            if not any(current.iterdir()):
                current.rmdir()
        except OSError:
            pass


def atomic_write_bytes(
    path: Path,
    data: bytes,
    readonly: bool = False,
    executable: bool = False,
    verify_sha: Optional[str] = None,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".stitch_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            make_writable(path)
        os.replace(tmp_path, path)
        if readonly:
            make_readonly(path, executable=executable)
        else:
            make_writable(path, executable=executable)
        digest = sha256_file(path)
        expected = verify_sha if verify_sha is not None else sha256_bytes(data)
        if digest != expected:
            raise VaultError(f"Post-write verification failed for {path}")
        return digest
    except Exception:
        if tmp_path.exists():
            safe_unlink(tmp_path)
        raise


class VaultLock:
    def __init__(self, root: Path) -> None:
        self._lock_path = root / VAULT_DIRNAME / LOCK_FILENAME
        self._fd: Optional[int] = None

    def __enter__(self) -> "VaultLock":
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(str(self._lock_path), flags, 0o644)
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            self._fd = fd
            return self
        except OSError as exc:
            os.close(fd)
            raise VaultError(
                f"Vault is locked by another stitch process ({self._lock_path})."
            ) from exc

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is None:
            return
        try:
            if os.name == "nt":
                os.lseek(self._fd, 0, os.SEEK_SET)
                msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None


def _find_vault_ancestor(start: Path) -> Optional[Path]:
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / VAULT_DIRNAME / MANIFEST_FILENAME).is_file():
            return candidate
    return None


def default_root() -> Path:
    hit = _find_vault_ancestor(Path.cwd())
    if hit is not None:
        return hit
    script_dir = SELF_PATH.parent
    hit = _find_vault_ancestor(script_dir)
    if hit is not None:
        return hit
    if script_dir.name.lower() in ("tools", "scripts", "bin"):
        return script_dir.parent
    return Path.cwd().resolve()


def vault_paths(root: Path) -> Tuple[Path, Path, Path, Path]:
    vault_dir = root / VAULT_DIRNAME
    shards_dir = vault_dir / SHARDS_SUBDIR
    snapshots_dir = vault_dir / SNAPSHOTS_SUBDIR
    manifest_path = vault_dir / MANIFEST_FILENAME
    return vault_dir, shards_dir, snapshots_dir, manifest_path


def get_limits(manifest: Dict) -> Tuple[int, int]:
    soft = int(manifest.get("soft_line_limit", DEFAULT_SOFT_LINE_LIMIT))
    hard = int(manifest.get("hard_line_limit", DEFAULT_HARD_LINE_LIMIT))
    return soft, max(soft, hard)


def get_ignored_dirs(manifest: Optional[Dict] = None) -> Set[str]:
    ignored = set(DEFAULT_IGNORED_DIRS)
    if manifest and isinstance(manifest.get("ignored_dirs"), list):
        for name in manifest["ignored_dirs"]:
            if isinstance(name, str) and name:
                ignored.add(name)
    return ignored


def load_manifest(root: Path, required: bool = True) -> Dict:
    _, _, _, manifest_path = vault_paths(root)
    if not manifest_path.exists():
        if required:
            raise VaultError(f"Manifest not found at {manifest_path}. Run 'park' first.")
        return {
            "version": MANIFEST_VERSION,
            "soft_line_limit": DEFAULT_SOFT_LINE_LIMIT,
            "hard_line_limit": DEFAULT_HARD_LINE_LIMIT,
            "targets": {},
        }
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("version") != MANIFEST_VERSION:
        raise VaultError(f"Unsupported manifest version: {data.get('version')}")
    if not isinstance(data.get("targets"), dict):
        raise VaultError("Corrupted manifest: 'targets' must be an object.")
    for target_rel, entry in data["targets"].items():
        validate_relpath(target_rel)
        confine_path(root, root / target_rel)
        for shard in entry.get("shards", []):
            validate_relpath(shard["origin_relpath"])
            validate_relpath(shard["vault_relpath"])
    return data


def save_manifest(root: Path, manifest: Dict) -> None:
    vault_dir, _, _, manifest_path = vault_paths(root)
    vault_dir.mkdir(parents=True, exist_ok=True)
    soft, hard = get_limits(manifest)
    manifest["soft_line_limit"] = soft
    manifest["hard_line_limit"] = hard
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(manifest_path, payload, readonly=False)


def assert_contiguous_indices(indices: Sequence[int], label: str) -> None:
    expected = list(range(1, len(indices) + 1))
    actual = list(indices)
    if actual != expected:
        raise VaultError(
            f"Non-contiguous shard indices for '{label}': found {actual}, expected {expected}. "
            f"Use 'reorder --compact' or restore missing part(s)."
        )


def discover_loose_shards(
    root: Path,
    ignored_dirs: Optional[Set[str]] = None,
) -> Dict[str, List[Tuple[int, Path, str, str]]]:
    skip = ignored_dirs if ignored_dirs is not None else set(DEFAULT_IGNORED_DIRS)
    groups: Dict[str, List[Tuple[int, Path, str, str]]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            if MALFORMED_SHARD_RE.match(filename):
                bad_rel = posix_rel(current_dir / filename, root)
                raise VaultError(
                    f"Invalid shard numbering in '{bad_rel}': indices must be 1-based without leading zeros."
                )
            match = SHARD_RE.match(filename)
            if not match:
                continue
            shard_path = current_dir / filename
            confine_path(root, shard_path)
            stem = match.group("stem")
            index = int(match.group("index"))
            ext = match.group("ext")
            target_path = current_dir / f"{stem}{ext}"
            target_rel = validate_relpath(posix_rel(target_path, root))
            groups.setdefault(target_rel, []).append((index, shard_path, stem, ext))
    for target_rel, items in groups.items():
        items.sort(key=lambda item: item[0])
        seen: Set[int] = set()
        for index, shard_path, _, _ in items:
            if index in seen:
                raise VaultError(f"Duplicate shard index {index} for {target_rel} ({shard_path})")
            seen.add(index)
    return groups


def scan_dir_shards_for_target(
    root: Path,
    directory: Path,
    stem: str,
    ext: str,
) -> List[Tuple[int, Path]]:
    found: List[Tuple[int, Path]] = []
    if not directory.exists():
        return found
    for entry in sorted(directory.iterdir()):
        if not entry.is_file():
            continue
        bad = MALFORMED_SHARD_RE.match(entry.name)
        if bad and bad.group("stem") == stem and bad.group("ext") == ext:
            raise VaultError(
                f"Invalid shard numbering '{entry.name}': indices must be 1-based without leading zeros."
            )
        match = SHARD_RE.match(entry.name)
        if not match:
            continue
        if match.group("stem") == stem and match.group("ext") == ext:
            confine_path(root, entry)
            found.append((int(match.group("index")), entry))
    found.sort(key=lambda item: item[0])
    seen: Set[int] = set()
    for index, shard_path in found:
        if index in seen:
            raise VaultError(f"Duplicate shard index {index} in {directory} ({shard_path.name})")
        seen.add(index)
    return found


def enforce_line_budget(
    label: str,
    lines: int,
    soft_limit: int,
    hard_limit: int,
    allow_overflow: bool,
    warnings: List[str],
) -> None:
    if lines > hard_limit:
        msg = f"{label}: {lines} lines exceeds hard ceiling ({hard_limit})"
        if not allow_overflow:
            raise VaultError(msg)
        warnings.append(f"OVERRIDE: {msg}")
    elif lines > soft_limit:
        warnings.append(f"SOFT_WARN: {label}: {lines} lines exceeds soft limit ({soft_limit})")


def _strip_bom_lf(data: bytes) -> bytes:
    body = data[3:] if data.startswith(b"\xef\xbb\xbf") else data
    return body.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _extract_shebang_preamble(data: bytes, allow_py_cookie: bool = False) -> Tuple[bytes, bytes]:
    lines = data.splitlines(keepends=True)
    preamble_count = 0
    if lines and lines[0].startswith(b"#!"):
        preamble_count = 1
        if allow_py_cookie and len(lines) > 1 and ENCODING_COOKIE_RE.match(lines[1]):
            preamble_count = 2
    elif allow_py_cookie and lines and ENCODING_COOKIE_RE.match(lines[0]):
        preamble_count = 1
    if preamble_count == 0:
        return b"", data
    return b"".join(lines[:preamble_count]), b"".join(lines[preamble_count:])


def _extract_css_charset(data: bytes) -> Tuple[bytes, bytes]:
    m = CSS_CHARSET_RE.match(data)
    if not m:
        return b"", data
    return data[: m.end()], data[m.end() :]


def render_assembled_bytes(
    ext: str,
    shard_payloads: List[Tuple[str, bytes]],
    raw_concat: bool = False,
) -> Tuple[bytes, bool]:
    if not shard_payloads:
        raise VaultError("Cannot assemble target with zero shards.")

    ext_lower = ext.lower()
    if raw_concat:
        chunks_raw: List[bytes] = []
        executable_raw = False
        for idx, (_, raw) in enumerate(shard_payloads):
            body = _strip_bom_lf(raw)
            if idx == 0 and body.startswith(b"#!"):
                executable_raw = True
            chunks_raw.append(body)
            if body and not body.endswith(b"\n"):
                chunks_raw.append(b"\n")
        return b"".join(chunks_raw), executable_raw

    banner_text = "@generated by stitch.py - DO NOT EDIT DIRECTLY"
    executable = False
    chunks: List[bytes] = []

    if ext_lower in C_LIKE_EXTS:
        chunks.append(f"/* {banner_text} */\n".encode("utf-8"))
        for marker_path, raw in shard_payloads:
            body = _strip_bom_lf(raw)
            chunks.append(f'#line 1 "{marker_path}"\n'.encode("utf-8"))
            chunks.append(body)
            if body and not body.endswith(b"\n"):
                chunks.append(b"\n")
    elif ext_lower in PY_EXTS or ext_lower in HASH_COMMENT_EXTS:
        first_marker, first_raw = shard_payloads[0]
        first_clean = _strip_bom_lf(first_raw)
        preamble, first_body = _extract_shebang_preamble(
            first_clean, allow_py_cookie=(ext_lower in PY_EXTS)
        )
        executable = preamble.startswith(b"#!")
        if preamble:
            chunks.append(preamble)
            if not preamble.endswith(b"\n"):
                chunks.append(b"\n")
        chunks.append(f"# {banner_text}\n".encode("utf-8"))
        chunks.append(f"# @shard: {first_marker}\n".encode("utf-8"))
        chunks.append(first_body)
        if first_body and not first_body.endswith(b"\n"):
            chunks.append(b"\n")
        for marker_path, raw in shard_payloads[1:]:
            body = _strip_bom_lf(raw)
            chunks.append(f"# @shard: {marker_path}\n".encode("utf-8"))
            chunks.append(body)
            if body and not body.endswith(b"\n"):
                chunks.append(b"\n")
    elif ext_lower in SLASH_COMMENT_EXTS:
        first_marker, first_raw = shard_payloads[0]
        first_clean = _strip_bom_lf(first_raw)
        preamble, first_body = _extract_shebang_preamble(first_clean, allow_py_cookie=False)
        executable = preamble.startswith(b"#!")
        if preamble:
            chunks.append(preamble)
            if not preamble.endswith(b"\n"):
                chunks.append(b"\n")
        chunks.append(f"// {banner_text}\n".encode("utf-8"))
        chunks.append(f"// @shard: {first_marker}\n".encode("utf-8"))
        chunks.append(first_body)
        if first_body and not first_body.endswith(b"\n"):
            chunks.append(b"\n")
        for marker_path, raw in shard_payloads[1:]:
            body = _strip_bom_lf(raw)
            chunks.append(f"// @shard: {marker_path}\n".encode("utf-8"))
            chunks.append(body)
            if body and not body.endswith(b"\n"):
                chunks.append(b"\n")
    elif ext_lower in CSS_EXTS:
        first_marker, first_raw = shard_payloads[0]
        first_clean = _strip_bom_lf(first_raw)
        preamble, first_body = _extract_css_charset(first_clean)
        if preamble:
            chunks.append(preamble)
        chunks.append(f"/* {banner_text} */\n".encode("utf-8"))
        chunks.append(f"/* @shard: {first_marker} */\n".encode("utf-8"))
        chunks.append(first_body)
        if first_body and not first_body.endswith(b"\n"):
            chunks.append(b"\n")
        for marker_path, raw in shard_payloads[1:]:
            body = _strip_bom_lf(raw)
            chunks.append(f"/* @shard: {marker_path} */\n".encode("utf-8"))
            chunks.append(body)
            if body and not body.endswith(b"\n"):
                chunks.append(b"\n")
    elif ext_lower in DASH_COMMENT_EXTS:
        chunks.append(f"-- {banner_text}\n".encode("utf-8"))
        for marker_path, raw in shard_payloads:
            body = _strip_bom_lf(raw)
            chunks.append(f"-- @shard: {marker_path}\n".encode("utf-8"))
            chunks.append(body)
            if body and not body.endswith(b"\n"):
                chunks.append(b"\n")
    else:
        for idx, (_, raw) in enumerate(shard_payloads):
            body = _strip_bom_lf(raw)
            if idx == 0 and body.startswith(b"#!"):
                executable = True
            chunks.append(body)
            if body and not body.endswith(b"\n"):
                chunks.append(b"\n")

    return b"".join(chunks), executable


def compute_diff_report(
    expected_bytes: bytes,
    actual_bytes: bytes,
    from_label: str,
    to_label: str,
    max_lines: int = 2000,
) -> Tuple[str, List[str]]:
    if expected_bytes == actual_bytes:
        return "identical", []
    if expected_bytes.replace(b"\r\n", b"\n") == actual_bytes.replace(b"\r\n", b"\n"):
        return "CRLF line-ending drift only", [
            f"--- {from_label}",
            f"+++ {to_label}",
            "@@ line endings differ (LF vs CRLF) @@",
        ]
    exp_lines = expected_bytes.decode("utf-8", errors="replace").splitlines()
    act_lines = actual_bytes.decode("utf-8", errors="replace").splitlines()
    diff_iter = difflib.unified_diff(
        exp_lines,
        act_lines,
        fromfile=from_label,
        tofile=to_label,
        lineterm="",
        n=2,
    )
    diff_lines: List[str] = []
    added = 0
    removed = 0
    first_hunk = ""
    for line in diff_iter:
        if len(diff_lines) < max_lines:
            diff_lines.append(line)
        if line.startswith("@@") and not first_hunk:
            first_hunk = line
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    loc = ""
    if first_hunk:
        m = re.search(r"\+(\d+)", first_hunk)
        if m:
            loc = f", first diff @ L{m.group(1)}"
    summary = f"+{added} / -{removed} lines{loc}"
    return summary, diff_lines


def render_parked_vault_bytes(root: Path, target_rel: str, entry: Dict) -> Tuple[bytes, bool, int]:
    shards = entry.get("shards", [])
    if not shards:
        raise VaultError(f"Parked target '{target_rel}' has zero shards in manifest.")
    indices = [int(s["index"]) for s in shards]
    assert_contiguous_indices(indices, target_rel)
    payloads: List[Tuple[str, bytes]] = []
    total_lines = 0
    for shard in shards:
        vault_rel = shard["vault_relpath"]
        origin_rel = shard["origin_relpath"]
        vault_path = confine_path(root, root / vault_rel)
        if not vault_path.is_file():
            raise VaultError(f"Missing vaulted shard: {vault_rel}")
        raw = vault_path.read_bytes()
        actual_sha = sha256_bytes(raw)
        if actual_sha != shard["sha256"]:
            raise VaultError(
                f"Vault integrity mismatch in {vault_rel} "
                f"(expected {shard['sha256'][:12]}, found {actual_sha[:12]})"
            )
        total_lines += count_lines(raw)
        payloads.append((origin_rel, raw))
    assembled, executable = render_assembled_bytes(entry["ext"], payloads)
    return assembled, executable, total_lines


def verify_parked_parity(
    root: Path,
    target_rel: str,
    entry: Dict,
    force: bool = False,
) -> Tuple[bytes, bool]:
    assembled, executable, _ = render_parked_vault_bytes(root, target_rel, entry)
    fresh_sha = sha256_bytes(assembled)
    target_path = confine_path(root, root / target_rel)
    manifest_sha = entry.get("target_sha256")

    if not target_path.exists():
        if force:
            return assembled, executable
        raise VaultError(
            f"Upstream artifact missing for '{target_rel}'. "
            f"Run 'assemble {target_rel}' or pass --force."
        )

    disk_bytes = target_path.read_bytes()
    if disk_bytes == assembled:
        return assembled, executable

    disk_sha = sha256_bytes(disk_bytes)
    if manifest_sha and disk_sha == manifest_sha and fresh_sha != manifest_sha:
        if force:
            return assembled, executable
        raise VaultError(
            f"Stale assembly format in '{target_rel}' (disk matches prior manifest digest "
            f"{manifest_sha[:12]}, canonical stitch is {fresh_sha[:12]}). "
            f"Run 'assemble {target_rel}' to refresh canonical markers, or pass --force."
        )

    summary, _ = compute_diff_report(assembled, disk_bytes, "vault(stitched)", target_rel, max_lines=32)
    if force:
        return assembled, executable
    raise VaultError(
        f"Drift detected in '{target_rel}' ({summary}). "
        f"Upstream file diverges from in-memory stitch of vaulted shards. "
        f"Pass --force to override."
    )


def check_staged_monolith_safety(root: Path, target_rel: str, entry: Dict, force: bool) -> None:
    target_path = confine_path(root, root / target_rel)
    if force or not target_path.exists():
        return
    trans_sha = entry.get("transient_sha256")
    disk_sha = sha256_file(target_path)
    if trans_sha is None:
        raise VaultError(
            f"Untracked monolith collision at '{target_rel}' while target is STAGED. "
            f"Remove it or pass --force to overwrite."
        )
    if disk_sha != trans_sha:
        raise VaultError(
            f"Transient monolith '{target_rel}' was modified directly on disk "
            f"(expected {trans_sha[:12]}, found {disk_sha[:12]}). "
            f"Discard edits or pass --force."
        )


def resolve_target(manifest: Dict, query: str) -> str:
    targets: Dict = manifest["targets"]
    normalized = query.replace("\\", "/").lstrip("./")
    if normalized in targets:
        return normalized
    basename_matches = [t for t in targets if Path(t).name == normalized]
    if len(basename_matches) == 1:
        return basename_matches[0]
    if len(basename_matches) > 1:
        raise VaultError(f"Ambiguous target '{query}': {', '.join(sorted(basename_matches))}")
    stem_matches = [t for t in targets if Path(t).stem == normalized]
    if len(stem_matches) == 1:
        return stem_matches[0]
    if len(stem_matches) > 1:
        raise VaultError(f"Ambiguous target '{query}': {', '.join(sorted(stem_matches))}")
    raise VaultError(f"Unknown target '{query}'. Run 'status' to list managed targets.")


def inspect_target_health(
    root: Path,
    target_rel: str,
    entry: Dict,
    soft_limit: int,
    hard_limit: int,
) -> Dict:
    _, _, snapshots_dir, _ = vault_paths(root)
    shards_info: List[Dict] = []
    diff_summary = ""
    diff_lines: List[str] = []
    diff_kind = ""
    health = "OK"

    target_path = root / target_rel
    state = entry["state"]

    if state == "STAGED":
        origin_dir = root / entry["origin_dir"]
        snap_dir = snapshots_dir / snapshot_key(target_rel)
        snap_by_name: Dict[str, Tuple[bytes, int, str]] = {}
        snap_payloads: List[Tuple[str, bytes]] = []
        for s_rec in entry.get("shards", []):
            sname = Path(s_rec["origin_relpath"]).name
            sfile = snap_dir / sname
            if sfile.is_file():
                sraw = sfile.read_bytes()
                snap_by_name[sname] = (sraw, count_lines(sraw), sha256_bytes(sraw))
                snap_payloads.append((s_rec["origin_relpath"], sraw))

        try:
            discovered = scan_dir_shards_for_target(root, origin_dir, entry["stem"], entry["ext"])
        except VaultError as exc:
            discovered = []
            health = "CORRUPT"
            diff_summary = str(exc)

        work_payloads: List[Tuple[str, bytes]] = []
        has_empty = False
        indices: List[int] = []
        for index, spath in discovered:
            indices.append(index)
            raw = spath.read_bytes()
            ln = count_lines(raw)
            digest = sha256_bytes(raw)
            rel_marker = posix_rel(spath, root)
            work_payloads.append((rel_marker, raw))
            badge = ""
            delta_lines = 0
            if len(raw) == 0:
                has_empty = True
                badge = "EMPTY"
            elif spath.name not in snap_by_name:
                badge = "NEW"
                delta_lines = ln
            else:
                _, old_ln, old_sha = snap_by_name[spath.name]
                if digest != old_sha:
                    badge = "MOD"
                    delta_lines = ln - old_ln
            shards_info.append({
                "index": index,
                "name": spath.name,
                "lines": ln,
                "sha256": digest,
                "exists": True,
                "badge": badge,
                "delta_lines": delta_lines,
            })

        expected_idx = list(range(1, len(indices) + 1))
        has_gap = (len(indices) == 0) or (indices != expected_idx)
        max_ln = max((s["lines"] for s in shards_info), default=0)
        tot_ln = sum(s["lines"] for s in shards_info)

        work_assembled: Optional[bytes] = None
        if work_payloads:
            work_assembled, _ = render_assembled_bytes(entry["ext"], work_payloads)

        if snap_payloads and work_assembled is not None:
            snap_assembled, _ = render_assembled_bytes(entry["ext"], snap_payloads)
            if snap_assembled != work_assembled:
                diff_summary, diff_lines = compute_diff_report(
                    snap_assembled, work_assembled, "pre-stage(snapshot)", "staged(working)"
                )
                diff_kind = "STAGED_EDIT"

        if health == "CORRUPT":
            pass
        elif not discovered:
            health = "CORRUPT"
        elif target_path.exists():
            trans_sha = entry.get("transient_sha256")
            disk_bytes = target_path.read_bytes()
            disk_sha = sha256_bytes(disk_bytes)
            if trans_sha is None or disk_sha != trans_sha:
                health = "DRIFT"
                if work_assembled is not None:
                    diff_summary, diff_lines = compute_diff_report(
                        work_assembled, disk_bytes, "staged(stitched)", target_rel
                    )
                    diff_kind = "DRIFT"
            elif work_assembled is not None and disk_bytes != work_assembled:
                health = "STALE_BUILD"
                diff_summary, diff_lines = compute_diff_report(
                    disk_bytes, work_assembled, f"{target_rel}(transient)", "staged(working)"
                )
                diff_kind = "STALE_BUILD"
            elif has_gap:
                health = "GAP"
            elif has_empty:
                health = "EMPTY"
            elif max_ln > hard_limit:
                health = "OVER_HARD"
            elif max_ln > soft_limit:
                health = "SOFT_WARN"
            else:
                health = "TRANSIENT"
        else:
            if has_gap:
                health = "GAP"
            elif has_empty:
                health = "EMPTY"
            elif max_ln > hard_limit:
                health = "OVER_HARD"
            elif max_ln > soft_limit:
                health = "SOFT_WARN"
            else:
                health = "OK"
    else:
        vault_corrupt = False
        payloads: List[Tuple[str, bytes]] = []
        indices = []
        for shard in entry.get("shards", []):
            vpath = root / shard["vault_relpath"]
            exists = vpath.is_file()
            indices.append(int(shard["index"]))
            if exists:
                raw = vpath.read_bytes()
                actual_sha = sha256_bytes(raw)
                ok_hash = actual_sha == shard["sha256"]
                if not ok_hash:
                    vault_corrupt = True
                ln = count_lines(raw)
                payloads.append((shard["origin_relpath"], raw))
            else:
                vault_corrupt = True
                ln = shard["lines"]
                actual_sha = shard["sha256"]
            shards_info.append({
                "index": shard["index"],
                "name": Path(shard["origin_relpath"]).name,
                "lines": ln,
                "sha256": actual_sha,
                "exists": exists,
                "badge": "" if exists and not vault_corrupt else "ERR",
                "delta_lines": 0,
            })

        max_ln = max((s["lines"] for s in shards_info), default=0)
        tot_ln = sum(s["lines"] for s in shards_info)
        expected_idx = list(range(1, len(indices) + 1))

        if vault_corrupt or not payloads or indices != expected_idx:
            health = "CORRUPT"
        elif not target_path.exists():
            health = "MISSING"
        else:
            stitched, _ = render_assembled_bytes(entry["ext"], payloads)
            disk_bytes = target_path.read_bytes()
            if disk_bytes != stitched:
                manifest_sha = entry.get("target_sha256")
                disk_sha = sha256_bytes(disk_bytes)
                if manifest_sha and disk_sha == manifest_sha:
                    health = "STALE_FMT"
                    diff_summary = "canonical marker format refresh needed (run 'assemble')"
                else:
                    health = "DRIFT"
                    diff_summary, diff_lines = compute_diff_report(
                        stitched, disk_bytes, "vault(stitched)", target_rel
                    )
                    diff_kind = "DRIFT"
            elif max_ln > hard_limit:
                health = "OVER_HARD"
            elif max_ln > soft_limit:
                health = "SOFT_WARN"
            else:
                health = "OK"

    return {
        "target": target_rel,
        "state": state,
        "shards": shards_info,
        "shard_count": len(shards_info),
        "max_lines": max_ln,
        "total_lines": tot_ln,
        "health": health,
        "diff_summary": diff_summary,
        "diff_lines": diff_lines,
        "diff_kind": diff_kind,
    }


def assemble_single_target(
    root: Path,
    target_rel: str,
    entry: Dict,
    soft_limit: int,
    hard_limit: int,
    force: bool,
    allow_overflow: bool,
    warnings: List[str],
) -> Tuple[str, int]:
    target_path = confine_path(root, root / target_rel)
    assert_not_self(target_path)
    state = entry["state"]
    shard_payloads: List[Tuple[str, bytes]] = []
    total_lines = 0

    if state == "STAGED":
        check_staged_monolith_safety(root, target_rel, entry, force=force)
        origin_dir = confine_path(root, root / entry["origin_dir"])
        discovered = scan_dir_shards_for_target(root, origin_dir, entry["stem"], entry["ext"])
        if not discovered:
            raise VaultError(f"Staged target '{target_rel}' has no working shards in {origin_dir}")
        assert_contiguous_indices([idx for idx, _ in discovered], target_rel)
        for _, shard_path in discovered:
            rel_marker = validate_relpath(posix_rel(shard_path, root))
            raw = normalize_shard_bytes(shard_path.read_bytes(), rel_marker, allow_empty=True)
            lines = count_lines(raw)
            enforce_line_budget(rel_marker, lines, soft_limit, hard_limit, allow_overflow, warnings)
            total_lines += lines
            shard_payloads.append((rel_marker, raw))
        assembled, executable = render_assembled_bytes(entry["ext"], shard_payloads)
    else:
        assembled, executable, total_lines = render_parked_vault_bytes(root, target_rel, entry)
        if target_path.exists() and not force:
            disk_bytes = target_path.read_bytes()
            if disk_bytes != assembled:
                manifest_sha = entry.get("target_sha256")
                if not (manifest_sha and sha256_bytes(disk_bytes) == manifest_sha):
                    summary, _ = compute_diff_report(
                        assembled, disk_bytes, "vault(stitched)", target_rel, max_lines=32
                    )
                    raise VaultError(
                        f"Drift detected in '{target_rel}' ({summary}). "
                        f"Use 'stage {target_rel}' or pass --force to overwrite."
                    )
        for shard in entry["shards"]:
            vpath = root / shard["vault_relpath"]
            lines = count_lines(vpath.read_bytes())
            enforce_line_budget(
                shard["origin_relpath"], lines, soft_limit, hard_limit, allow_overflow, warnings
            )

    new_sha = sha256_bytes(assembled)
    if not target_path.exists() or target_path.read_bytes() != assembled:
        atomic_write_bytes(target_path, assembled, readonly=True, executable=executable, verify_sha=new_sha)
    else:
        make_readonly(target_path, executable=executable)

    if state == "STAGED":
        entry["transient_sha256"] = new_sha
    else:
        entry["target_sha256"] = new_sha
        entry["transient_sha256"] = None
    return new_sha, total_lines


def reorder_staged_target_impl(
    root: Path,
    manifest: Dict,
    target_rel: str,
    insert_after: Optional[int] = None,
    insert_before: Optional[int] = None,
    order_spec: Optional[Sequence[int]] = None,
    compact: bool = False,
) -> List[str]:
    entry = manifest["targets"][target_rel]
    if entry["state"] != "STAGED":
        raise VaultError(f"Target '{target_rel}' must be STAGED before reordering.")

    ops_chosen = sum(
        1 for opt in (insert_after is not None, insert_before is not None, order_spec is not None, compact) if opt
    )
    if ops_chosen != 1:
        raise VaultError("Specify exactly one reorder mode: --insert-after, --insert-before, --order, or --compact.")

    origin_dir = confine_path(root, root / entry["origin_dir"])
    stem = entry["stem"]
    ext = entry["ext"]
    discovered = scan_dir_shards_for_target(root, origin_dir, stem, ext)
    if not discovered:
        raise VaultError(f"No working shards found for '{target_rel}' in {origin_dir}.")

    by_index: Dict[int, Path] = {idx: p for idx, p in discovered}
    existing_indices = [idx for idx, _ in discovered]
    plan_moves: List[Tuple[Path, Path]] = []
    create_empty: Optional[Path] = None
    logs: List[str] = []

    if insert_before is not None:
        if insert_before < 1:
            raise VaultError("--insert-before requires an index >= 1.")
        insert_after = insert_before - 1

    if insert_after is not None:
        assert_contiguous_indices(existing_indices, target_rel)
        n = len(existing_indices)
        if insert_after < 0 or insert_after > n:
            raise VaultError(f"--insert-after must be between 0 and {n} (got {insert_after}).")
        slot_idx = insert_after + 1
        for old_idx in range(slot_idx, n + 1):
            src = by_index[old_idx]
            dst = origin_dir / f"{stem}.part{old_idx + 1}{ext}"
            plan_moves.append((src, dst))
        create_empty = origin_dir / f"{stem}.part{slot_idx}{ext}"
        logs.append(f"REORDER {target_rel}: inserted blank slot {create_empty.name} (shifted {len(plan_moves)} shard(s))")
    elif order_spec is not None:
        order_list = list(order_spec)
        if len(order_list) != len(existing_indices) or set(order_list) != set(existing_indices):
            raise VaultError(
                f"--order must be a permutation of existing indices {existing_indices}, got {order_list}."
            )
        for new_idx, old_idx in enumerate(order_list, start=1):
            src = by_index[old_idx]
            dst = origin_dir / f"{stem}.part{new_idx}{ext}"
            if src != dst:
                plan_moves.append((src, dst))
        logs.append(f"REORDER {target_rel}: applied order {order_list} -> 1..{len(order_list)}")
    elif compact:
        for new_idx, old_idx in enumerate(existing_indices, start=1):
            src = by_index[old_idx]
            dst = origin_dir / f"{stem}.part{new_idx}{ext}"
            if src != dst:
                plan_moves.append((src, dst))
        logs.append(f"REORDER {target_rel}: compacted {existing_indices} -> 1..{len(existing_indices)}")

    src_set = {src.resolve() for src, _ in plan_moves}
    for _, dst in plan_moves:
        confine_path(root, dst)
        if dst.exists() and dst.resolve() not in src_set and dst.resolve() not in {p.resolve() for p in by_index.values()}:
            raise VaultError(f"Refusing to overwrite unrelated file during reorder: {dst}")
    if create_empty is not None:
        confine_path(root, create_empty)
        if create_empty.exists() and create_empty.resolve() not in src_set:
            raise VaultError(f"Refusing to overwrite existing file at insertion slot: {create_empty}")

    token = secrets.token_hex(6)
    phase1: List[Tuple[Path, Path, Path]] = []
    phase2_done: List[Tuple[Path, Path]] = []
    try:
        for idx, (src, dst) in enumerate(plan_moves):
            tmp = origin_dir / f".stitch_reord_{token}_{idx}.tmp"
            make_writable(src)
            os.replace(src, tmp)
            phase1.append((src, tmp, dst))
        for src, tmp, dst in phase1:
            os.replace(tmp, dst)
            make_writable(dst)
            phase2_done.append((src, dst))
        if create_empty is not None:
            atomic_write_bytes(create_empty, b"", readonly=False)
    except Exception:
        for src, dst in reversed(phase2_done):
            if dst.exists() and not src.exists():
                try:
                    os.replace(dst, src)
                except OSError:
                    pass
        for src, tmp, _ in reversed(phase1):
            if tmp.exists() and not src.exists():
                try:
                    os.replace(tmp, src)
                except OSError:
                    pass
        raise

    for _, dst in plan_moves:
        logs.append(f"        -> {posix_rel(dst, root)}")
    if create_empty is not None:
        logs.append(f"        +  {posix_rel(create_empty, root)} (0 lines, ready to populate)")
    return logs


def stage_targets_impl(
    root: Path,
    manifest: Dict,
    target_rels: Sequence[str],
    force: bool = False,
    insert_after: Optional[int] = None,
    insert_before: Optional[int] = None,
) -> List[str]:
    _, _, snapshots_dir, _ = vault_paths(root)
    unique_targets = list(dict.fromkeys(target_rels))

    if (insert_after is not None or insert_before is not None) and len(unique_targets) != 1:
        raise VaultError("--insert-after / --insert-before requires staging exactly one target.")

    prechecked: List[Tuple[str, List[Tuple[Dict, Path, Path, bytes]]]] = []
    for target_rel in unique_targets:
        entry = manifest["targets"][target_rel]
        if entry["state"] == "STAGED":
            raise VaultError(f"Target '{target_rel}' is already STAGED.")
        assert_not_self(root / target_rel)
        verify_parked_parity(root, target_rel, entry, force=force)
        shard_items: List[Tuple[Dict, Path, Path, bytes]] = []
        for shard in entry["shards"]:
            vault_path = confine_path(root, root / shard["vault_relpath"])
            origin_path = confine_path(root, root / shard["origin_relpath"])
            if origin_path.exists():
                raise VaultError(f"Refusing to overwrite existing file at {shard['origin_relpath']}")
            shard_items.append((shard, vault_path, origin_path, vault_path.read_bytes()))
        prechecked.append((target_rel, shard_items))

    logs: List[str] = []
    for target_rel, shard_items in prechecked:
        entry = manifest["targets"][target_rel]
        snap_dir = snapshots_dir / snapshot_key(target_rel)
        if snap_dir.exists():
            safe_rmtree(snap_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)

        written_origins: List[Path] = []
        try:
            for shard, _, origin_path, raw in shard_items:
                snap_file = snap_dir / Path(shard["origin_relpath"]).name
                atomic_write_bytes(snap_file, raw, readonly=True, verify_sha=shard["sha256"])
                atomic_write_bytes(origin_path, raw, readonly=False, verify_sha=shard["sha256"])
                written_origins.append(origin_path)
        except Exception:
            for op in written_origins:
                safe_unlink(op)
            safe_rmtree(snap_dir)
            raise

        entry["state"] = "STAGED"
        entry["transient_sha256"] = None
        save_manifest(root, manifest)

        for _, vault_path, _, _ in shard_items:
            safe_unlink(vault_path)
        target_path = root / target_rel
        if target_path.exists():
            safe_unlink(target_path)

        logs.append(
            f"STAGED  {target_rel} -> {len(shard_items)} editable shard(s) (upstream monolith removed):"
        )
        for shard, _, _, _ in shard_items:
            logs.append(f"        {shard['origin_relpath']} ({shard['lines']} lines)")

        if insert_after is not None or insert_before is not None:
            logs.extend(
                reorder_staged_target_impl(
                    root,
                    manifest,
                    target_rel,
                    insert_after=insert_after,
                    insert_before=insert_before,
                )
            )

    _, shards_dir, _, _ = vault_paths(root)
    prune_empty_dirs(shards_dir)
    return logs


def commit_targets_impl(
    root: Path,
    manifest: Dict,
    target_rels: Sequence[str],
    force: bool = False,
    allow_overflow: bool = False,
) -> Tuple[List[str], List[str]]:
    _, shards_dir, snapshots_dir, _ = vault_paths(root)
    soft_limit, hard_limit = get_limits(manifest)
    unique_targets = list(dict.fromkeys(target_rels))
    warnings: List[str] = []

    prepared: List[Tuple[str, List[Tuple[int, Path, str, bytes, int, str]], bytes, bool, int]] = []
    for target_rel in unique_targets:
        entry = manifest["targets"][target_rel]
        if entry["state"] != "STAGED":
            raise VaultError(f"Target '{target_rel}' is not STAGED (state={entry['state']}).")
        assert_not_self(root / target_rel)
        check_staged_monolith_safety(root, target_rel, entry, force=force)
        origin_dir = confine_path(root, root / entry["origin_dir"])
        discovered = scan_dir_shards_for_target(root, origin_dir, entry["stem"], entry["ext"])
        if not discovered:
            raise VaultError(f"No working shards found for '{target_rel}' in {origin_dir}")
        assert_contiguous_indices([idx for idx, _ in discovered], target_rel)

        records: List[Tuple[int, Path, str, bytes, int, str]] = []
        payloads: List[Tuple[str, bytes]] = []
        total_lines = 0
        for index, shard_path in discovered:
            rel = validate_relpath(posix_rel(shard_path, root))
            norm = normalize_shard_bytes(shard_path.read_bytes(), rel, allow_empty=False)
            lines = count_lines(norm)
            enforce_line_budget(rel, lines, soft_limit, hard_limit, allow_overflow, warnings)
            digest = sha256_bytes(norm)
            records.append((index, shard_path, rel, norm, lines, digest))
            payloads.append((rel, norm))
            total_lines += lines

        assembled, executable = render_assembled_bytes(entry["ext"], payloads)
        prepared.append((target_rel, records, assembled, executable, total_lines))

    logs: List[str] = []
    for target_rel, staged_records, assembled, executable, total_lines in prepared:
        entry = manifest["targets"][target_rel]
        old_vault_paths = {root / s["vault_relpath"] for s in entry["shards"]}
        new_vault_paths: Set[Path] = set()
        new_manifest_shards: List[Dict] = []

        for index, _, origin_rel, norm, lines, digest in staged_records:
            vault_dest = confine_path(root, shards_dir / origin_rel)
            atomic_write_bytes(vault_dest, norm, readonly=True, verify_sha=digest)
            new_vault_paths.add(vault_dest)
            new_manifest_shards.append({
                "index": index,
                "lines": lines,
                "origin_relpath": origin_rel,
                "sha256": digest,
                "vault_relpath": posix_rel(vault_dest, root),
            })

        new_sha = sha256_bytes(assembled)
        target_path = confine_path(root, root / target_rel)
        atomic_write_bytes(target_path, assembled, readonly=True, executable=executable, verify_sha=new_sha)

        entry["shards"] = new_manifest_shards
        entry["state"] = "PARKED"
        entry["target_sha256"] = new_sha
        entry["transient_sha256"] = None
        save_manifest(root, manifest)

        for _, shard_path, _, _, _, _ in staged_records:
            safe_unlink(shard_path)
        for stale_vp in old_vault_paths - new_vault_paths:
            safe_unlink(stale_vp)
        safe_rmtree(snapshots_dir / snapshot_key(target_rel))
        logs.append(
            f"COMMIT  {target_rel} ({len(new_manifest_shards)} shards, {total_lines} lines, "
            f"sha256={new_sha[:12]})"
        )

    prune_empty_dirs(shards_dir)
    prune_empty_dirs(snapshots_dir)
    return logs, warnings


def abort_targets_impl(root: Path, manifest: Dict, target_rels: Sequence[str]) -> List[str]:
    _, shards_dir, snapshots_dir, _ = vault_paths(root)
    unique_targets = list(dict.fromkeys(target_rels))

    restored_plans: List[Tuple[str, List[Tuple[Dict, bytes]], bytes, bool]] = []
    for target_rel in unique_targets:
        entry = manifest["targets"][target_rel]
        if entry["state"] != "STAGED":
            raise VaultError(f"Target '{target_rel}' is not STAGED.")
        snap_dir = snapshots_dir / snapshot_key(target_rel)
        if not snap_dir.exists():
            raise VaultError(f"Rollback snapshot missing for '{target_rel}' at {snap_dir}")
        shard_blobs: List[Tuple[Dict, bytes]] = []
        payloads: List[Tuple[str, bytes]] = []
        for shard in entry["shards"]:
            snap_file = snap_dir / Path(shard["origin_relpath"]).name
            if not snap_file.is_file():
                raise VaultError(f"Snapshot corrupted: missing {snap_file.name}")
            raw = snap_file.read_bytes()
            if sha256_bytes(raw) != shard["sha256"]:
                raise VaultError(f"Snapshot hash mismatch for {snap_file.name}")
            shard_blobs.append((shard, raw))
            payloads.append((shard["origin_relpath"], raw))
        assembled, executable = render_assembled_bytes(entry["ext"], payloads)
        restored_plans.append((target_rel, shard_blobs, assembled, executable))

    logs: List[str] = []
    for target_rel, shard_blobs, assembled, executable in restored_plans:
        entry = manifest["targets"][target_rel]
        for shard, raw in shard_blobs:
            vault_dest = confine_path(root, root / shard["vault_relpath"])
            atomic_write_bytes(vault_dest, raw, readonly=True, verify_sha=shard["sha256"])

        new_sha = sha256_bytes(assembled)
        target_path = confine_path(root, root / target_rel)
        atomic_write_bytes(target_path, assembled, readonly=True, executable=executable, verify_sha=new_sha)

        entry["state"] = "PARKED"
        entry["target_sha256"] = new_sha
        entry["transient_sha256"] = None
        save_manifest(root, manifest)

        origin_dir = confine_path(root, root / entry["origin_dir"])
        for _, working_shard in scan_dir_shards_for_target(root, origin_dir, entry["stem"], entry["ext"]):
            safe_unlink(working_shard)
        safe_rmtree(snapshots_dir / snapshot_key(target_rel))
        logs.append(f"ABORTED {target_rel} (restored pre-stage vault snapshot)")

    prune_empty_dirs(shards_dir)
    prune_empty_dirs(snapshots_dir)
    return logs


def clean_targets_impl(
    root: Path,
    manifest: Dict,
    target_rels: Sequence[str],
    force: bool = False,
) -> List[str]:
    unique_targets = list(dict.fromkeys(target_rels))
    logs: List[str] = []
    for target_rel in unique_targets:
        entry = manifest["targets"][target_rel]
        if entry["state"] != "STAGED":
            raise VaultError(f"Target '{target_rel}' is not STAGED.")
        check_staged_monolith_safety(root, target_rel, entry, force=force)

    for target_rel in unique_targets:
        entry = manifest["targets"][target_rel]
        target_path = confine_path(root, root / target_rel)
        removed = target_path.exists()
        entry["transient_sha256"] = None
        save_manifest(root, manifest)
        if removed:
            safe_unlink(target_path)
            logs.append(f"CLEANED {target_rel} (removed transient monolith)")
        else:
            logs.append(f"CLEAN   {target_rel} (no transient monolith present)")
    return logs


def eject_targets_impl(
    root: Path,
    manifest: Dict,
    target_rels: Sequence[str],
    force: bool = False,
) -> List[str]:
    _, shards_dir, snapshots_dir, _ = vault_paths(root)
    unique_targets = list(dict.fromkeys(target_rels))
    plans: List[Tuple[str, bytes, bool, List[Path]]] = []

    for target_rel in unique_targets:
        entry = manifest["targets"][target_rel]
        assert_not_self(root / target_rel)
        cleanup_files: List[Path] = []
        payloads: List[Tuple[str, bytes]] = []
        if entry["state"] == "PARKED":
            verify_parked_parity(root, target_rel, entry, force=force)
            for shard in entry["shards"]:
                vp = confine_path(root, root / shard["vault_relpath"])
                payloads.append((shard["origin_relpath"], vp.read_bytes()))
                cleanup_files.append(vp)
        else:
            check_staged_monolith_safety(root, target_rel, entry, force=force)
            origin_dir = confine_path(root, root / entry["origin_dir"])
            discovered = scan_dir_shards_for_target(root, origin_dir, entry["stem"], entry["ext"])
            if not discovered:
                raise VaultError(f"No working shards found for staged target '{target_rel}'.")
            assert_contiguous_indices([idx for idx, _ in discovered], target_rel)
            for _, sp in discovered:
                rel = posix_rel(sp, root)
                payloads.append((rel, normalize_shard_bytes(sp.read_bytes(), rel, allow_empty=False)))
                cleanup_files.append(sp)
            for shard in entry["shards"]:
                vp = root / shard["vault_relpath"]
                if vp.exists():
                    cleanup_files.append(vp)
        raw_bytes, executable = render_assembled_bytes(entry["ext"], payloads, raw_concat=True)
        plans.append((target_rel, raw_bytes, executable, cleanup_files))

    logs: List[str] = []
    for target_rel, raw_bytes, executable, cleanup_files in plans:
        target_path = confine_path(root, root / target_rel)
        new_sha = atomic_write_bytes(target_path, raw_bytes, readonly=False, executable=executable)
        del manifest["targets"][target_rel]
        save_manifest(root, manifest)
        for path in cleanup_files:
            safe_unlink(path)
        safe_rmtree(snapshots_dir / snapshot_key(target_rel))
        logs.append(
            f"EJECTED {target_rel} (pure writable monolith, {count_lines(raw_bytes)} lines, sha256={new_sha[:12]})"
        )

    prune_empty_dirs(shards_dir)
    prune_empty_dirs(snapshots_dir)
    return logs


def recover_vault_impl(root: Path, manifest: Dict) -> List[str]:
    vault_dir, shards_dir, snapshots_dir, _ = vault_paths(root)
    logs: List[str] = []

    for dirpath, _, filenames in os.walk(vault_dir):
        for filename in sorted(filenames):
            if filename.startswith(".stitch_"):
                stray = Path(dirpath) / filename
                safe_unlink(stray)
                logs.append(f"PURGED  temp file {posix_rel(stray, root)}")

    tracked_vault: Set[str] = set()
    active_snap_keys: Set[str] = set()

    for target_rel, entry in sorted(manifest["targets"].items()):
        skey = snapshot_key(target_rel)
        if entry["state"] == "PARKED":
            snap_dir = snapshots_dir / skey
            if snap_dir.exists():
                safe_rmtree(snap_dir)
                logs.append(f"PURGED  stale snapshot for PARKED target {target_rel}")
            for shard in entry["shards"]:
                tracked_vault.add(shard["vault_relpath"])
                origin_path = root / shard["origin_relpath"]
                if origin_path.is_file() and sha256_file(origin_path) == shard["sha256"]:
                    safe_unlink(origin_path)
                    logs.append(f"PURGED  duplicate committed shard {shard['origin_relpath']}")
        else:
            active_snap_keys.add(skey)
            for shard in entry["shards"]:
                vp = root / shard["vault_relpath"]
                snap_file = snapshots_dir / skey / Path(shard["origin_relpath"]).name
                if vp.is_file() and snap_file.is_file() and sha256_file(vp) == shard["sha256"]:
                    safe_unlink(vp)
                    logs.append(f"PURGED  leftover vault shard for STAGED target {shard['vault_relpath']}")

    if snapshots_dir.exists():
        for child in sorted(snapshots_dir.iterdir()):
            if child.name not in active_snap_keys:
                if child.is_dir():
                    safe_rmtree(child)
                else:
                    safe_unlink(child)
                logs.append(f"PURGED  orphan snapshot entry {posix_rel(child, root)}")

    if shards_dir.exists():
        for dirpath, _, filenames in os.walk(shards_dir):
            for filename in sorted(filenames):
                full = Path(dirpath) / filename
                rel = posix_rel(full, root)
                if rel not in tracked_vault:
                    logs.append(f"WARN    untracked vault file retained (inspect manually): {rel}")

    prune_empty_dirs(shards_dir)
    prune_empty_dirs(snapshots_dir)
    if not logs:
        logs.append("Vault clean; nothing to recover.")
    return logs


def verify_vault_impl(
    root: Path,
    manifest: Dict,
    strict: bool = False,
    allow_overflow: bool = False,
) -> Tuple[List[str], List[str], int]:
    _, shards_dir, snapshots_dir, _ = vault_paths(root)
    soft_limit, hard_limit = get_limits(manifest)
    errors: List[str] = []
    warnings: List[str] = []

    try:
        loose = discover_loose_shards(root, get_ignored_dirs(manifest))
        for _, items in sorted(loose.items()):
            for _, path, _, _ in items:
                errors.append(f"Orphan shard in active tree: {posix_rel(path, root)}")
    except VaultError as exc:
        errors.append(str(exc))

    if snapshots_dir.exists():
        for dirpath, _, filenames in os.walk(snapshots_dir):
            for filename in sorted(filenames):
                rel = posix_rel(Path(dirpath) / filename, root)
                errors.append(f"Residual snapshot file inside vault: {rel} (run 'recover')")

    tracked_vault_files: Set[str] = set()
    for target_rel, entry in sorted(manifest["targets"].items()):
        if entry["state"] != "PARKED":
            errors.append(f"Target '{target_rel}' is {entry['state']} (must be PARKED for Gate 0)")
            continue

        indices = [int(s["index"]) for s in entry["shards"]]
        if indices != list(range(1, len(indices) + 1)):
            errors.append(f"Non-contiguous shard indices in manifest for '{target_rel}': {indices}")
            continue

        shard_payloads: List[Tuple[str, bytes]] = []
        shards_ok = True
        for shard in entry["shards"]:
            vault_rel = shard["vault_relpath"]
            origin_rel = shard["origin_relpath"]
            tracked_vault_files.add(vault_rel)
            vault_path = root / vault_rel
            if not vault_path.is_file():
                errors.append(f"Missing vaulted shard: {vault_rel}")
                shards_ok = False
                continue
            data = vault_path.read_bytes()
            actual_sha = sha256_bytes(data)
            if actual_sha != shard["sha256"]:
                errors.append(
                    f"Vault hash mismatch in {vault_rel} "
                    f"(manifest={shard['sha256'][:12]}, disk={actual_sha[:12]})"
                )
                shards_ok = False
                continue
            try:
                norm = normalize_shard_bytes(data, origin_rel, allow_empty=False)
                if norm != data:
                    warnings.append(f"NORM_WARN: {vault_rel} has non-LF/BOM bytes (re-commit to normalize)")
            except VaultError as exc:
                errors.append(str(exc))
                shards_ok = False
                continue
            lines = count_lines(data)
            if lines > hard_limit and not allow_overflow:
                errors.append(f"Hard ceiling violation: {origin_rel} has {lines} > {hard_limit} lines")
            elif lines > soft_limit:
                msg = f"{origin_rel} has {lines} > {soft_limit} soft limit"
                if strict:
                    errors.append(f"Strict soft-limit violation: {msg}")
                else:
                    warnings.append(f"SOFT_WARN: {msg}")
            shard_payloads.append((origin_rel, data))

        if not shards_ok:
            continue

        expected_bytes, _ = render_assembled_bytes(entry["ext"], shard_payloads)
        expected_sha = sha256_bytes(expected_bytes)
        if expected_sha != entry.get("target_sha256"):
            errors.append(f"Manifest target_sha256 stale for '{target_rel}' (run 'assemble')")

        target_path = root / target_rel
        if not target_path.is_file():
            errors.append(f"Missing assembled artifact: {target_rel}")
        else:
            disk_bytes = target_path.read_bytes()
            if disk_bytes != expected_bytes:
                summary, _ = compute_diff_report(
                    expected_bytes, disk_bytes, "vault(stitched)", target_rel, max_lines=32
                )
                errors.append(f"Artifact parity failure in '{target_rel}' ({summary})")

    if shards_dir.exists():
        for dirpath, _, filenames in os.walk(shards_dir):
            for filename in sorted(filenames):
                rel = posix_rel(Path(dirpath) / filename, root)
                if rel not in tracked_vault_files:
                    errors.append(f"Untracked file inside vault: {rel}")

    return errors, warnings, len(tracked_vault_files)


def fuzzy_match_affine(query: str, text: str) -> Optional[Tuple[int, List[int]]]:
    q = query.strip().lower()
    if not q:
        return (0, [])
    m = len(q)
    n = len(text)
    if m > n:
        return None
    tl = text.lower()

    scan = 0
    for ch in q:
        scan = tl.find(ch, scan)
        if scan == -1:
            return None
        scan += 1

    if m > 48 or n > 256:
        positions: List[int] = []
        pos = 0
        for ch in q:
            pos = tl.find(ch, pos)
            positions.append(pos)
            pos += 1
        return (0, positions)

    bonus = [0] * n
    bonus[0] = 14
    for j in range(1, n):
        prev_c = text[j - 1]
        if prev_c in "/\\_-. ":
            bonus[j] = 12
        elif text[j].isupper() and prev_c.islower():
            bonus[j] = 8

    neg_inf = -10**9
    gap_open = 4
    gap_ext = 1
    match_dp = [[neg_inf] * n for _ in range(m)]
    prev_j = [[-1] * n for _ in range(m)]

    q0 = q[0]
    for j in range(n - m + 1):
        if tl[j] == q0:
            match_dp[0][j] = 10 + bonus[j] - j

    for i in range(1, m):
        qi = q[i]
        prev_row = match_dp[i - 1]
        cur_row = match_dp[i]
        cur_prev = prev_j[i]
        best_gap_val = neg_inf
        best_gap_k = -1
        upper_j = n - (m - i) + 1
        for j in range(i, upper_j):
            if j >= 2:
                k = j - 2
                pv = prev_row[k]
                if pv > neg_inf:
                    g_cand = pv + gap_ext * k
                    if g_cand > best_gap_val:
                        best_gap_val = g_cand
                        best_gap_k = k
            if tl[j] != qi:
                continue
            best_sc = neg_inf
            best_p = -1
            if prev_row[j - 1] > neg_inf:
                best_sc = prev_row[j - 1] + 20 + bonus[j]
                best_p = j - 1
            if best_gap_val > neg_inf:
                g_sc = best_gap_val - gap_open - gap_ext * (j - 1) + 10 + bonus[j]
                if g_sc > best_sc:
                    best_sc = g_sc
                    best_p = best_gap_k
            cur_row[j] = best_sc
            cur_prev[j] = best_p

    last_row = match_dp[m - 1]
    end_j = -1
    best_final = neg_inf
    for j in range(m - 1, n):
        val = last_row[j]
        if val > neg_inf:
            adj = val - (n - m)
            if adj > best_final:
                best_final = adj
                end_j = j

    if end_j == -1:
        return None

    positions = [0] * m
    cur_j = end_j
    for i in range(m - 1, -1, -1):
        positions[i] = cur_j
        cur_j = prev_j[i][cur_j]
    return (best_final, positions)


def ansi_clip_pad(s: str, width: int) -> str:
    if width <= 0:
        return ""
    out: List[str] = []
    vis = 0
    pos = 0
    length = len(s)
    while pos < length and vis < width:
        if s[pos] == "\x1b":
            m = ANSI_SGR_RE.match(s, pos)
            if m:
                out.append(m.group(0))
                pos = m.end()
                continue
        out.append(s[pos])
        vis += 1
        pos += 1
    if vis < width:
        out.append(" " * (width - vis))
    out.append(SGR_RESET)
    return "".join(out)


def highlight_path(path_str: str, positions: Sequence[int], base_sgr: str) -> str:
    if not positions:
        return f"{base_sgr}{path_str}"
    pos_set = set(positions)
    out: List[str] = [base_sgr]
    in_hl = False
    for idx, ch in enumerate(path_str):
        want_hl = idx in pos_set
        if want_hl and not in_hl:
            out.append(f"{SGR_BOLD}{SGR_BRIGHT_CYAN}")
            in_hl = True
        elif not want_hl and in_hl:
            out.append(f"{SGR_RESET}{base_sgr}")
            in_hl = False
        out.append(ch)
    if in_hl:
        out.append(f"{SGR_RESET}{base_sgr}")
    return "".join(out)


def health_color(health: str) -> str:
    if health == "OK":
        return SGR_GREEN
    if health in ("TRANSIENT",):
        return SGR_BRIGHT_CYAN
    if health in ("SOFT_WARN", "STALE_BUILD", "STALE_FMT", "EMPTY"):
        return SGR_YELLOW
    return SGR_RED


def state_color(state: str) -> str:
    return SGR_MAGENTA if state == "STAGED" else SGR_CYAN


def colorize_diff_line(line: str) -> str:
    if line.startswith("@@"):
        return f"{SGR_CYAN}{line}{SGR_RESET}"
    if line.startswith("+++") or line.startswith("---"):
        return f"{SGR_BOLD}{SGR_WHITE}{line}{SGR_RESET}"
    if line.startswith("+"):
        return f"{SGR_GREEN}{line}{SGR_RESET}"
    if line.startswith("-"):
        return f"{SGR_RED}{line}{SGR_RESET}"
    return f"{SGR_DIM}{line}{SGR_RESET}"


class TerminalSession:
    def __init__(self) -> None:
        self._active = False
        self._win_handle = None
        self._win_old_mode: Optional[int] = None
        self._posix_fd: Optional[int] = None
        self._posix_old_attrs = None
        self._old_winch = None
        self._resized = False
        self.utf8 = "utf" in (getattr(sys.stdout, "encoding", "") or "").lower()
        self.prev_frame: List[str] = []

    def can_use_raw_vt(self) -> bool:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return False
        if os.name == "nt":
            try:
                k32 = ctypes.windll.kernel32
                handle = k32.GetStdHandle(-11)
                if not handle or handle == -1:
                    return False
                mode = ctypes.c_ulong()
                if not k32.GetConsoleMode(handle, ctypes.byref(mode)):
                    return False
                if k32.SetConsoleMode(handle, mode.value | 0x0004):
                    k32.SetConsoleMode(handle, mode.value)
                    return True
                return False
            except Exception:
                return False
        term = os.environ.get("TERM", "")
        return bool(term and term.lower() != "dumb")

    def _write_raw(self, text: str) -> None:
        data = text.encode("utf-8", errors="replace")
        buf = getattr(sys.stdout, "buffer", None)
        if buf is not None:
            buf.write(data)
            buf.flush()
        else:
            sys.stdout.write(text)
            sys.stdout.flush()

    def _on_winch(self, signum, frame) -> None:
        self._resized = True

    def __enter__(self) -> "TerminalSession":
        if os.name == "nt":
            k32 = ctypes.windll.kernel32
            handle = k32.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            if handle and handle != -1 and k32.GetConsoleMode(handle, ctypes.byref(mode)):
                self._win_handle = handle
                self._win_old_mode = mode.value
                k32.SetConsoleMode(handle, mode.value | 0x0004)
        else:
            fd = sys.stdin.fileno()
            self._posix_fd = fd
            self._posix_old_attrs = termios.tcgetattr(fd)
            tty.setraw(fd)
            if hasattr(signal, "SIGWINCH"):
                self._old_winch = signal.getsignal(signal.SIGWINCH)
                signal.signal(signal.SIGWINCH, self._on_winch)
        self._active = True
        self._write_raw("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._active:
            try:
                self._write_raw(f"{SGR_RESET}\x1b[?25h\x1b[?1049l")
            except Exception:
                pass
            self._active = False
        if os.name == "nt":
            if self._win_handle is not None and self._win_old_mode is not None:
                try:
                    ctypes.windll.kernel32.SetConsoleMode(self._win_handle, self._win_old_mode)
                except Exception:
                    pass
        else:
            if self._old_winch is not None and hasattr(signal, "SIGWINCH"):
                try:
                    signal.signal(signal.SIGWINCH, self._old_winch)
                except Exception:
                    pass
            if self._posix_fd is not None and self._posix_old_attrs is not None:
                try:
                    termios.tcsetattr(self._posix_fd, termios.TCSADRAIN, self._posix_old_attrs)
                except Exception:
                    pass

    def render(self, lines: List[str]) -> None:
        chunks: List[str] = ["\x1b[?2026h"]
        total = max(len(lines), len(self.prev_frame))
        if len(lines) != len(self.prev_frame) or self._resized:
            self._resized = False
            self.prev_frame = []
            chunks.append("\x1b[2J")
        for idx in range(total):
            cur = lines[idx] if idx < len(lines) else ""
            prev = self.prev_frame[idx] if idx < len(self.prev_frame) else None
            if cur != prev:
                chunks.append(f"\x1b[{idx + 1};1H{cur}\x1b[K")
        chunks.append("\x1b[?2026l")
        if len(chunks) > 2:
            self._write_raw("".join(chunks))
        self.prev_frame = list(lines)

    def read_key(self) -> str:
        if os.name == "nt":
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                ext = msvcrt.getwch()
                return {
                    "H": "UP",
                    "P": "DOWN",
                    "K": "LEFT",
                    "M": "RIGHT",
                    "I": "PGUP",
                    "Q": "PGDN",
                    "G": "HOME",
                    "O": "END",
                    "S": "DEL",
                }.get(ext, "")
            if ch == "\r":
                return "ENTER"
            if ch == "\x1b":
                return "ESC"
            if ch in ("\x08", "\x7f"):
                return "BACKSPACE"
            if ch == "\x03":
                return "CTRL_C"
            if ch == "\x01":
                return "CTRL_A"
            if ch == "\t":
                return "TAB"
            return ch

        fd = self._posix_fd if self._posix_fd is not None else sys.stdin.fileno()
        while True:
            if self._resized:
                return "RESIZE"
            ready, _, _ = select.select([fd], [], [], 0.12)
            if ready:
                break
        b0 = os.read(fd, 1)
        if not b0:
            return "ESC"
        if b0 == b"\x1b":
            if not select.select([fd], [], [], 0.025)[0]:
                return "ESC"
            b1 = os.read(fd, 1)
            if b1 in (b"[", b"O"):
                seq = b""
                while select.select([fd], [], [], 0.015)[0] and len(seq) < 6:
                    c = os.read(fd, 1)
                    seq += c
                    if c.isalpha() or c == b"~":
                        break
                return {
                    b"A": "UP",
                    b"B": "DOWN",
                    b"C": "RIGHT",
                    b"D": "LEFT",
                    b"H": "HOME",
                    b"F": "END",
                    b"1~": "HOME",
                    b"4~": "END",
                    b"5~": "PGUP",
                    b"6~": "PGDN",
                    b"3~": "DEL",
                }.get(seq, "")
            return "ESC"
        if b0 in (b"\r", b"\n"):
            return "ENTER"
        if b0 in (b"\x7f", b"\x08"):
            return "BACKSPACE"
        if b0 == b"\x03":
            return "CTRL_C"
        if b0 == b"\x01":
            return "CTRL_A"
        if b0 == b"\t":
            return "TAB"
        if b0[0] >= 0xC0:
            need = 1 if b0[0] < 0xE0 else (2 if b0[0] < 0xF0 else 3)
            rest = os.read(fd, need)
            return (b0 + rest).decode("utf-8", errors="ignore")
        return b0.decode("ascii", errors="ignore")


def _build_bar(lines: int, soft_limit: int, hard_limit: int, width: int, utf8: bool) -> str:
    if width <= 0:
        return ""
    fill_ch = "\u2588" if utf8 else "#"
    empty_ch = "\u2591" if utf8 else "."
    tick_ch = "\u2506" if utf8 else "|"
    denom = float(max(1, hard_limit))
    ratio = min(1.0, lines / denom)
    filled = int(round(ratio * width))
    soft_pos = min(width - 1, max(0, int(round((soft_limit / denom) * width)) - 1))
    color = SGR_RED if lines > hard_limit else (SGR_YELLOW if lines > soft_limit else SGR_GREEN)

    out: List[str] = []
    for idx in range(width):
        if idx == soft_pos and soft_limit < hard_limit:
            t_col = color if idx < filled else SGR_YELLOW
            out.append(f"{t_col}{tick_ch}")
        elif idx < filled:
            out.append(f"{color}{fill_ch}")
        else:
            out.append(f"{SGR_DIM}{empty_ch}")
    out.append(SGR_RESET)
    return "".join(out)


def _parse_reorder_command(raw: str) -> Tuple[Optional[int], Optional[int], Optional[List[int]], bool]:
    tokens = raw.strip().split()
    if not tokens:
        raise VaultError("Empty reorder command.")
    op = tokens[0].lower()
    if op == "compact" and len(tokens) == 1:
        return None, None, None, True
    if op in ("insert-after", "after", "ia") and len(tokens) == 2:
        return int(tokens[1]), None, None, False
    if op in ("insert-before", "before", "ib") and len(tokens) == 2:
        return None, int(tokens[1]), None, False
    if op == "order" and len(tokens) == 2:
        spec = [int(tok) for tok in tokens[1].split(",") if tok.strip()]
        if not spec:
            raise VaultError("Invalid order list.")
        return None, None, spec, False
    raise VaultError("Syntax: insert-after K | insert-before K | order 1,3,2 | compact")


def _fallback_indexed_prompt(title: str, records: List[Dict]) -> List[str]:
    print(f"\n{title}")
    print("-" * 82)
    for idx, rec in enumerate(records, start=1):
        print(
            f"  {idx:>2}) {rec['target']:<36} {rec['state']:<7} "
            f"{rec['shard_count']:>2}sh  max={rec['max_lines']:<4}  {rec['health']}"
        )
    print("-" * 82)
    raw = input("Select indices (e.g. 1,3 or 1-4), 'all', or 'q' to cancel: ").strip().lower()
    if not raw or raw in ("q", "quit", "cancel"):
        return []
    if raw == "all":
        return [r["target"] for r in records]
    chosen: List[str] = []
    seen: Set[int] = set()
    for token in re.split(r"[,\s]+", raw):
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            if parts[0].isdigit() and parts[1].isdigit():
                lo, hi = int(parts[0]), int(parts[1])
                for k in range(min(lo, hi), max(lo, hi) + 1):
                    if 1 <= k <= len(records) and k not in seen:
                        seen.add(k)
                        chosen.append(records[k - 1]["target"])
        elif token.isdigit():
            k = int(token)
            if 1 <= k <= len(records) and k not in seen:
                seen.add(k)
                chosen.append(records[k - 1]["target"])
    return chosen


def run_native_tui(
    title: str,
    records: List[Dict],
    soft_limit: int,
    hard_limit: int,
    workbench_ctx: Optional[Dict] = None,
) -> List[str]:
    if not records:
        return []

    term = TerminalSession()
    if not term.can_use_raw_vt():
        if sys.stdin.isatty() and sys.stdout.isatty() and workbench_ctx is None:
            return _fallback_indexed_prompt(title, records)
        raise VaultError("Interactive selection requires a TTY; pass explicit target(s) or --all.")

    sort_modes = ("name", "max_lines", "total_lines", "health")
    sort_idx = 0
    query = ""
    input_mode = ""
    reorder_input = ""
    reorder_target = ""
    show_inspector = True
    show_help = False
    diff_modal_scroll: Optional[int] = None
    selected: Set[str] = set()
    cursor = 0
    scroll = 0
    status_msg = ""
    status_is_err = False
    health_rank = {
        "CORRUPT": 0,
        "DRIFT": 1,
        "MISSING": 2,
        "GAP": 3,
        "OVER_HARD": 4,
        "STALE_BUILD": 5,
        "STALE_FMT": 6,
        "EMPTY": 7,
        "SOFT_WARN": 8,
        "TRANSIENT": 9,
        "OK": 10,
    }

    def compute_visible() -> List[Tuple[Dict, List[int]]]:
        matched: List[Tuple[int, Dict, List[int]]] = []
        for rec in records:
            if query:
                res = fuzzy_match_affine(query, rec["target"])
                if res is None:
                    continue
                matched.append((res[0], rec, res[1]))
            else:
                matched.append((0, rec, []))
        mode = sort_modes[sort_idx]
        if query:
            matched.sort(key=lambda item: (-item[0], item[1]["target"]))
        elif mode == "max_lines":
            matched.sort(key=lambda item: (-item[1]["max_lines"], item[1]["target"]))
        elif mode == "total_lines":
            matched.sort(key=lambda item: (-item[1]["total_lines"], item[1]["target"]))
        elif mode == "health":
            matched.sort(key=lambda item: (health_rank.get(item[1]["health"], 99), item[1]["target"]))
        else:
            matched.sort(key=lambda item: item[1]["target"])
        return [(rec, pos) for _, rec, pos in matched]

    def reload_workbench_records() -> None:
        nonlocal records
        if workbench_ctx is None:
            return
        root = workbench_ctx["root"]
        manifest = load_manifest(root, required=True)
        workbench_ctx["manifest"] = manifest
        s_lim, h_lim = get_limits(manifest)
        records = [
            inspect_target_health(root, t, e, s_lim, h_lim)
            for t, e in sorted(manifest["targets"].items())
        ]
        valid = {r["target"] for r in records}
        selected.intersection_update(valid)

    with term:
        utf8 = term.utf8
        vsep = "\u2502" if utf8 else "|"
        hsep = "\u2500" if utf8 else "-"
        arrow = "\u25b8" if utf8 else ">"
        dot = "\u2022" if utf8 else "*"
        chk_on = "[x]"
        chk_off = "[ ]"

        while True:
            tsize = shutil.get_terminal_size((110, 30))
            cols = max(60, tsize.columns)
            rows = max(14, tsize.lines)
            visible = compute_visible()

            if visible:
                cursor = max(0, min(cursor, len(visible) - 1))
            else:
                cursor = 0

            cur_rec = visible[cursor][0] if visible else None

            if diff_modal_scroll is not None:
                d_lines = cur_rec["diff_lines"] if cur_rec else []
                body_h = max(3, rows - 3)
                max_scr = max(0, len(d_lines) - body_h)
                diff_modal_scroll = max(0, min(diff_modal_scroll, max_scr))
                frame = []
                d_title = cur_rec["target"] if cur_rec else ""
                d_kind = cur_rec["diff_kind"] if cur_rec else ""
                d_sum = cur_rec["diff_summary"] if cur_rec else ""
                hdr = f"{SGR_BG_HEADER} {SGR_BOLD}{SGR_WHITE}DIFF INSPECTOR // {d_title} {SGR_RESET}{SGR_BG_HEADER}{SGR_CYAN}[{d_kind}] {SGR_DIM}{d_sum}"
                frame.append(ansi_clip_pad(hdr, cols))
                frame.append(ansi_clip_pad(f" {SGR_DIM}{hsep * max(1, cols - 2)}{SGR_RESET}", cols))
                for i in range(body_h):
                    di = diff_modal_scroll + i
                    if di < len(d_lines):
                        frame.append(ansi_clip_pad(" " + colorize_diff_line(d_lines[di]), cols))
                    else:
                        frame.append(ansi_clip_pad("", cols))
                foot = (
                    f"{SGR_BG_FOOTER} {SGR_WHITE}Up/Dn/PgUp/PgDn{SGR_DIM}:scroll  "
                    f"{SGR_WHITE}Home/End{SGR_DIM}:jump  {SGR_WHITE}d/Esc/q{SGR_DIM}:close  "
                    f"{SGR_DIM}({diff_modal_scroll + 1}-{min(len(d_lines), diff_modal_scroll + body_h)}/{len(d_lines)})"
                )
                frame.append(ansi_clip_pad(foot, cols))
                term.render(frame)
                key = term.read_key()
                if key == "RESIZE":
                    continue
                if key in ("d", "ESC", "q"):
                    diff_modal_scroll = None
                elif key in ("UP", "k"):
                    diff_modal_scroll = max(0, diff_modal_scroll - 1)
                elif key in ("DOWN", "j"):
                    diff_modal_scroll = min(max_scr, diff_modal_scroll + 1)
                elif key == "PGUP":
                    diff_modal_scroll = max(0, diff_modal_scroll - body_h)
                elif key == "PGDN":
                    diff_modal_scroll = min(max_scr, diff_modal_scroll + body_h)
                elif key == "HOME":
                    diff_modal_scroll = 0
                elif key == "END":
                    diff_modal_scroll = max_scr
                elif key == "CTRL_C":
                    return []
                continue

            if show_help:
                help_rows = [
                    " NAVIGATION & SELECTION",
                    "   Up/Dn, j/k, PgUp/PgDn   Move cursor",
                    "   Space / a / Ctrl+A      Toggle selection / select all visible",
                    "   /                       Affine-gap fuzzy filter targets",
                    "   o (or s in picker)      Cycle sort (name, max_lines, total, health)",
                    "   i                       Toggle split shard & live diff inspector",
                    "   d                       Open full-screen in-memory unified diff",
                    "",
                    " VAULT WORKBENCH ACTIONS",
                    "   s                       Stage PARKED target(s) (deletes monolith)",
                    "   c                       Commit STAGED target(s) (re-parks & builds)",
                    "   x                       Abort STAGED target(s) (restores snapshot)",
                    "   b                       Assemble read-only monolith (transient if STAGED)",
                    "   k                       Clean transient monolith on STAGED target(s)",
                    "   R                       Reorder STAGED target (insert-after/before/order/compact)",
                    "   v                       Run Gate 0 verification (full in-memory parity)",
                    "   r                       Reload vault & re-stitch parity check",
                    "   ? / Esc / q             Close help / quit",
                ]
                frame = [
                    ansi_clip_pad(f"{SGR_BG_HEADER} {SGR_BOLD}{SGR_WHITE}STITCH WORKBENCH // KEYBIND REFERENCE", cols),
                    ansi_clip_pad(f" {SGR_DIM}{hsep * max(1, cols - 2)}{SGR_RESET}", cols),
                ]
                for i in range(max(1, rows - 3)):
                    line = help_rows[i] if i < len(help_rows) else ""
                    sgr = f"{SGR_BOLD}{SGR_CYAN}" if line.startswith(" ") and line.strip().isupper() else SGR_WHITE
                    frame.append(ansi_clip_pad(f"{SGR_BG_MODAL}{sgr}{line}", cols))
                frame.append(ansi_clip_pad(f"{SGR_BG_FOOTER} {SGR_WHITE}Press any key to close help", cols))
                term.render(frame)
                key = term.read_key()
                if key == "CTRL_C":
                    return []
                if key != "RESIZE":
                    show_help = False
                continue

            header_rows = 4
            footer_rows = 2
            body_rows = max(3, rows - header_rows - footer_rows)

            if cursor < scroll:
                scroll = cursor
            elif cursor >= scroll + body_rows:
                scroll = cursor - body_rows + 1
            scroll = max(0, min(scroll, max(0, len(visible) - body_rows)))

            use_split = show_inspector and cols >= 96
            right_w = min(50, max(38, cols // 3)) if use_split else 0
            left_w = (cols - right_w - 1) if use_split else cols

            parked_cnt = sum(1 for r in records if r["state"] == "PARKED")
            staged_cnt = sum(1 for r in records if r["state"] == "STAGED")
            alert_cnt = sum(1 for r in records if r["health"] not in ("OK", "TRANSIENT"))
            total_repo_lines = sum(r["total_lines"] for r in records)
            peak_shard_lines = max((r["max_lines"] for r in records), default=0)
            peak_pct = int(round((peak_shard_lines / float(max(1, hard_limit))) * 100.0))
            gate_ready = staged_cnt == 0 and alert_cnt == 0

            frame = []

            mode_tag = f"sort:{sort_modes[sort_idx]}"
            sel_tag = f"sel:{len(selected)}/{len(records)}"
            hdr_left = f"{SGR_BG_HEADER} {SGR_BOLD}{SGR_WHITE}{title}{SGR_RESET}{SGR_BG_HEADER}  {SGR_DIM}{mode_tag}  {sel_tag}"
            frame.append(ansi_clip_pad(hdr_left, cols))

            gate_badge = f"{SGR_GREEN}GATE0:READY" if gate_ready else f"{SGR_YELLOW}GATE0:PENDING"
            peak_col = SGR_RED if peak_shard_lines > hard_limit else (
                SGR_YELLOW if peak_shard_lines > soft_limit else SGR_GREEN
            )
            kpi_bar = (
                f"{SGR_BG_KPI} {SGR_CYAN}PARKED:{parked_cnt}{SGR_RESET}{SGR_BG_KPI} "
                f"{SGR_DIM}{dot}{SGR_RESET}{SGR_BG_KPI} "
                f"{SGR_MAGENTA}STAGED:{staged_cnt}{SGR_RESET}{SGR_BG_KPI} "
                f"{SGR_DIM}{dot}{SGR_RESET}{SGR_BG_KPI} "
                f"{(SGR_RED if alert_cnt else SGR_GREEN)}ALERT:{alert_cnt}{SGR_RESET}{SGR_BG_KPI} "
                f"{SGR_DIM}{dot}{SGR_RESET}{SGR_BG_KPI} "
                f"{SGR_WHITE}LOC:{total_repo_lines:,}{SGR_RESET}{SGR_BG_KPI} "
                f"{SGR_DIM}{dot}{SGR_RESET}{SGR_BG_KPI} "
                f"{peak_col}PEAK:{peak_shard_lines}L ({peak_pct}%){SGR_RESET}{SGR_BG_KPI} "
                f"{SGR_DIM}{dot}{SGR_RESET}{SGR_BG_KPI} {gate_badge}"
            )
            frame.append(ansi_clip_pad(kpi_bar, cols))

            if input_mode == "search":
                s_bar = f" {SGR_BRIGHT_CYAN}FILTER /{SGR_RESET} {SGR_WHITE}{query}{SGR_BRIGHT_CYAN}_{SGR_RESET}  {SGR_DIM}({len(visible)} match)"
            elif input_mode == "reorder":
                s_bar = (
                    f" {SGR_MAGENTA}REORDER [{reorder_target}]:{SGR_RESET} "
                    f"{SGR_WHITE}{reorder_input}{SGR_BRIGHT_CYAN}_{SGR_RESET}  "
                    f"{SGR_DIM}(insert-after K | insert-before K | order 1,3,2 | compact)"
                )
            elif query:
                s_bar = f" {SGR_CYAN}FILTER:{SGR_RESET} {query}  {SGR_DIM}({len(visible)} match | / edit | Esc clear)"
            else:
                s_bar = f" {SGR_DIM}Press / to fuzzy-filter  |  d:full diff  |  ?:help  |  limits: soft={soft_limit}, hard={hard_limit}"
            frame.append(ansi_clip_pad(s_bar, cols))

            path_w = max(18, left_w - 41)
            col_hdr_l = (
                f" {SGR_DIM}     {'TARGET':<{path_w}} {'STATE':<7} {'SH':>2} {'MAX':>4} {'TOT':>5} {'HEALTH'}{SGR_RESET}"
            )
            if use_split:
                col_hdr_r = f" {SGR_BOLD}{SGR_CYAN}SHARD & PARITY INSPECTOR{SGR_RESET}"
                frame.append(
                    ansi_clip_pad(col_hdr_l, left_w)
                    + f"{SGR_DIM}{vsep}{SGR_RESET}"
                    + ansi_clip_pad(col_hdr_r, right_w)
                )
            else:
                frame.append(ansi_clip_pad(col_hdr_l, cols))

            insp_lines: List[str] = []
            if use_split:
                if cur_rec is not None:
                    insp_lines.append(f" {SGR_BOLD}{SGR_WHITE}{cur_rec['target']}{SGR_RESET}")
                    insp_lines.append(
                        f" {state_color(cur_rec['state'])}{cur_rec['state']}{SGR_RESET}  "
                        f"{health_color(cur_rec['health'])}{cur_rec['health']}{SGR_RESET}  "
                        f"{SGR_DIM}tot={cur_rec['total_lines']}L{SGR_RESET}"
                    )
                    if cur_rec["diff_summary"]:
                        insp_lines.append(f" {SGR_YELLOW}{cur_rec['diff_summary']}{SGR_RESET}")
                    insp_lines.append(f" {SGR_DIM}{hsep * max(1, right_w - 2)}{SGR_RESET}")
                    bar_w = max(10, right_w - 21)
                    for sh in cur_rec["shards"]:
                        sh_name = sh["name"]
                        badge = sh.get("badge", "")
                        d_ln = sh.get("delta_lines", 0)
                        badge_txt = ""
                        if badge:
                            b_col = SGR_RED if badge in ("ERR", "EMPTY") else (
                                SGR_GREEN if badge == "NEW" else SGR_YELLOW
                            )
                            d_str = f" {d_ln:+d}L" if d_ln else ""
                            badge_txt = f" {b_col}[{badge}{d_str}]{SGR_RESET}"
                        max_name_w = max(10, right_w - 15)
                        if len(sh_name) > max_name_w:
                            sh_name = "..." + sh_name[-(max_name_w - 3):]
                        l_col = SGR_RED if sh["lines"] > hard_limit else (
                            SGR_YELLOW if sh["lines"] > soft_limit else SGR_GREEN
                        )
                        insp_lines.append(f" {SGR_WHITE}{sh_name}{SGR_RESET}{badge_txt}")
                        bar = _build_bar(sh["lines"], soft_limit, hard_limit, bar_w, utf8)
                        insp_lines.append(
                            f"   {bar} {l_col}{sh['lines']:>4}L{SGR_RESET} {SGR_DIM}{sh['sha256'][:7]}{SGR_RESET}"
                        )
                    if cur_rec["diff_lines"] and len(insp_lines) < body_rows - 2:
                        insp_lines.append(f" {SGR_DIM}{hsep * max(1, right_w - 2)}{SGR_RESET}")
                        insp_lines.append(
                            f" {SGR_BOLD}{SGR_CYAN}LIVE DIFF ({cur_rec['diff_kind']}){SGR_RESET} {SGR_DIM}[d:expand]{SGR_RESET}"
                        )
                        for dl in cur_rec["diff_lines"]:
                            if len(insp_lines) >= body_rows:
                                break
                            insp_lines.append(" " + colorize_diff_line(dl))
                else:
                    insp_lines.append(f" {SGR_DIM}No matching targets.{SGR_RESET}")

            for row_i in range(body_rows):
                item_i = scroll + row_i
                if item_i < len(visible):
                    rec, match_pos = visible[item_i]
                    is_cur = item_i == cursor
                    is_sel = rec["target"] in selected
                    bg = SGR_BG_CURSOR if is_cur else ""
                    cur_mark = f"{SGR_BRIGHT_CYAN}{arrow}" if is_cur else " "
                    chk = f"{SGR_GREEN}{chk_on}" if is_sel else f"{SGR_DIM}{chk_off}"
                    t_disp = rec["target"]
                    if len(t_disp) > path_w:
                        t_disp = t_disp[: path_w - 1] + "~"
                    pad_spaces = " " * max(0, path_w - len(t_disp))
                    t_hl = highlight_path(t_disp, [p for p in match_pos if p < len(t_disp)], f"{bg}{SGR_WHITE}")
                    left_line = (
                        f"{bg} {cur_mark} {chk}{SGR_RESET}{bg} "
                        f"{t_hl}{pad_spaces} "
                        f"{state_color(rec['state'])}{rec['state']:<7}{SGR_RESET}{bg} "
                        f"{rec['shard_count']:>2} {rec['max_lines']:>4} {rec['total_lines']:>5} "
                        f"{health_color(rec['health'])}{rec['health']}{SGR_RESET}"
                    )
                else:
                    left_line = ""

                if use_split:
                    r_line = insp_lines[row_i] if row_i < len(insp_lines) else ""
                    frame.append(
                        ansi_clip_pad(left_line, left_w)
                        + f"{SGR_DIM}{vsep}{SGR_RESET}"
                        + ansi_clip_pad(r_line, right_w)
                    )
                else:
                    frame.append(ansi_clip_pad(left_line, cols))

            if status_msg:
                st_col = SGR_RED if status_is_err else SGR_GREEN
                frame.append(ansi_clip_pad(f" {st_col}{status_msg}{SGR_RESET}", cols))
            else:
                scroll_info = f"{cursor + 1}/{len(visible)}" if visible else "0/0"
                frame.append(ansi_clip_pad(f" {SGR_DIM}Row {scroll_info}{SGR_RESET}", cols))

            if workbench_ctx is not None:
                help_txt = (
                    f"{SGR_BG_FOOTER} {SGR_WHITE}Spc{SGR_DIM}:sel  "
                    f"{SGR_WHITE}s{SGR_DIM}:stage  {SGR_WHITE}c{SGR_DIM}:commit  "
                    f"{SGR_WHITE}x{SGR_DIM}:abort  {SGR_WHITE}b{SGR_DIM}:build  "
                    f"{SGR_WHITE}k{SGR_DIM}:clean  {SGR_WHITE}R{SGR_DIM}:reorder  "
                    f"{SGR_WHITE}d{SGR_DIM}:diff  {SGR_WHITE}v{SGR_DIM}:verify  "
                    f"{SGR_WHITE}?{SGR_DIM}:help  {SGR_WHITE}q{SGR_DIM}:quit"
                )
            else:
                help_txt = (
                    f"{SGR_BG_FOOTER} {SGR_WHITE}Up/Dn{SGR_DIM}:move  "
                    f"{SGR_WHITE}Space{SGR_DIM}:toggle  {SGR_WHITE}a{SGR_DIM}:all  "
                    f"{SGR_WHITE}/{SGR_DIM}:filter  {SGR_WHITE}s{SGR_DIM}:sort  "
                    f"{SGR_WHITE}d{SGR_DIM}:diff  {SGR_WHITE}Enter{SGR_DIM}:confirm  "
                    f"{SGR_WHITE}Esc/q{SGR_DIM}:cancel"
                )
            frame.append(ansi_clip_pad(help_txt, cols))

            term.render(frame)
            key = term.read_key()
            if key == "RESIZE":
                continue

            status_msg = ""
            status_is_err = False

            if key == "CTRL_C":
                return []

            if input_mode == "search":
                if key in ("ENTER", "ESC"):
                    input_mode = ""
                elif key == "BACKSPACE":
                    query = query[:-1]
                    cursor = 0
                elif len(key) == 1 and key.isprintable():
                    query += key
                    cursor = 0
                continue

            if input_mode == "reorder":
                if key == "ESC":
                    input_mode = ""
                    reorder_input = ""
                elif key == "BACKSPACE":
                    reorder_input = reorder_input[:-1]
                elif key == "ENTER":
                    cmd_str = reorder_input.strip()
                    input_mode = ""
                    reorder_input = ""
                    if cmd_str and workbench_ctx is not None:
                        try:
                            ia, ib, ord_spec, do_cmp = _parse_reorder_command(cmd_str)
                            root = workbench_ctx["root"]
                            with VaultLock(root):
                                manifest = load_manifest(root, required=True)
                                logs = reorder_staged_target_impl(
                                    root,
                                    manifest,
                                    reorder_target,
                                    insert_after=ia,
                                    insert_before=ib,
                                    order_spec=ord_spec,
                                    compact=do_cmp,
                                )
                            reload_workbench_records()
                            status_msg = logs[0] if logs else "Reordered."
                        except (VaultError, ValueError) as exc:
                            status_msg = str(exc)
                            status_is_err = True
                elif len(key) == 1 and key.isprintable():
                    reorder_input += key
                continue

            if key in ("UP", "k") and workbench_ctx is None:
                if visible:
                    cursor = (cursor - 1) % len(visible)
            elif key == "UP":
                if visible:
                    cursor = (cursor - 1) % len(visible)
            elif key in ("DOWN", "j"):
                if visible:
                    cursor = (cursor + 1) % len(visible)
            elif key == "PGUP":
                cursor = max(0, cursor - body_rows)
            elif key == "PGDN":
                if visible:
                    cursor = min(len(visible) - 1, cursor + body_rows)
            elif key == "HOME":
                cursor = 0
            elif key == "END":
                if visible:
                    cursor = len(visible) - 1
            elif key == " ":
                if cur_rec is not None:
                    t = cur_rec["target"]
                    if t in selected:
                        selected.remove(t)
                    else:
                        selected.add(t)
            elif key in ("a", "CTRL_A"):
                vis_targets = {r["target"] for r, _ in visible}
                if vis_targets and vis_targets.issubset(selected):
                    selected.difference_update(vis_targets)
                else:
                    selected.update(vis_targets)
            elif key == "/":
                input_mode = "search"
            elif key == "i":
                show_inspector = not show_inspector
            elif key == "?":
                show_help = True
            elif key == "d":
                if cur_rec is not None and cur_rec["diff_lines"]:
                    diff_modal_scroll = 0
                else:
                    status_msg = "No in-memory diff for focused target."
            elif key == "ESC":
                if query:
                    query = ""
                    cursor = 0
                else:
                    return []
            elif key == "q":
                return []
            elif workbench_ctx is None:
                if key == "s":
                    sort_idx = (sort_idx + 1) % len(sort_modes)
                elif key == "ENTER":
                    if selected:
                        return sorted(selected)
                    if cur_rec is not None:
                        return [cur_rec["target"]]
                    status_msg = "No target available."
                    status_is_err = True
            else:
                if key == "o":
                    sort_idx = (sort_idx + 1) % len(sort_modes)
                elif key == "r":
                    reload_workbench_records()
                    status_msg = "Reloaded vault & re-verified in-memory parity."
                elif key == "R":
                    if cur_rec is None or cur_rec["state"] != "STAGED":
                        status_msg = "Focus a STAGED target to reorder its shards."
                        status_is_err = True
                    else:
                        reorder_target = cur_rec["target"]
                        reorder_input = ""
                        input_mode = "reorder"
                elif key in ("s", "c", "x", "b", "k", "v"):
                    root = workbench_ctx["root"]
                    active_set = sorted(selected) if selected else (
                        [cur_rec["target"]] if cur_rec is not None else []
                    )
                    try:
                        if key == "v":
                            manifest = load_manifest(root, required=True)
                            errs, warns, sh_cnt = verify_vault_impl(
                                root, manifest, strict=False, allow_overflow=False
                            )
                            if errs:
                                status_msg = f"VERIFY FAILED ({len(errs)}): {errs[0]}"
                                status_is_err = True
                            else:
                                status_msg = (
                                    f"Gate 0 PASSED ({len(manifest['targets'])} targets, "
                                    f"{sh_cnt} shards, {len(warns)} warn)."
                                )
                        else:
                            with VaultLock(root):
                                manifest = load_manifest(root, required=True)
                                if key == "s":
                                    parked = [t for t in active_set if manifest["targets"][t]["state"] == "PARKED"]
                                    if not parked:
                                        raise VaultError("Select at least one PARKED target to stage.")
                                    stage_targets_impl(root, manifest, parked, force=False)
                                    selected.difference_update(parked)
                                    status_msg = f"Staged {len(parked)} target(s) (monolith removed)."
                                elif key == "c":
                                    staged = [t for t in active_set if manifest["targets"][t]["state"] == "STAGED"]
                                    if not staged:
                                        raise VaultError("Select at least one STAGED target to commit.")
                                    _, warns = commit_targets_impl(
                                        root, manifest, staged, force=False, allow_overflow=False
                                    )
                                    selected.difference_update(staged)
                                    w_note = f" ({len(warns)} soft warn)" if warns else ""
                                    status_msg = f"Committed {len(staged)} target(s){w_note}."
                                elif key == "x":
                                    staged = [t for t in active_set if manifest["targets"][t]["state"] == "STAGED"]
                                    if not staged:
                                        raise VaultError("Select at least one STAGED target to abort.")
                                    abort_targets_impl(root, manifest, staged)
                                    selected.difference_update(staged)
                                    status_msg = f"Aborted {len(staged)} target(s)."
                                elif key == "k":
                                    staged = [t for t in active_set if manifest["targets"][t]["state"] == "STAGED"]
                                    if not staged:
                                        raise VaultError("Select at least one STAGED target to clean.")
                                    clean_targets_impl(root, manifest, staged, force=False)
                                    selected.difference_update(staged)
                                    status_msg = f"Cleaned transient monolith on {len(staged)} target(s)."
                                elif key == "b":
                                    s_lim, h_lim = get_limits(manifest)
                                    build_list = active_set if active_set else sorted(manifest["targets"].keys())
                                    warns = []
                                    for t in build_list:
                                        assemble_single_target(
                                            root,
                                            t,
                                            manifest["targets"][t],
                                            s_lim,
                                            h_lim,
                                            force=False,
                                            allow_overflow=False,
                                            warnings=warns,
                                        )
                                    save_manifest(root, manifest)
                                    status_msg = f"Assembled {len(build_list)} target(s)."
                            reload_workbench_records()
                    except VaultError as exc:
                        status_msg = str(exc)
                        status_is_err = True


def _pick_targets_interactively(
    root: Path,
    manifest: Dict,
    title: str,
    allowed_state: Optional[str] = None,
) -> List[str]:
    soft_limit, hard_limit = get_limits(manifest)
    recs: List[Dict] = []
    for target_rel, entry in sorted(manifest["targets"].items()):
        if allowed_state is not None and entry["state"] != allowed_state:
            continue
        recs.append(inspect_target_health(root, target_rel, entry, soft_limit, hard_limit))
    if not recs:
        state_desc = f"{allowed_state} " if allowed_state else ""
        print(f"No {state_desc}targets available.")
        return []
    return run_native_tui(title, recs, soft_limit, hard_limit)


def cmd_park(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=False)
        if args.soft_limit is not None:
            manifest["soft_line_limit"] = args.soft_limit
        if args.hard_limit is not None:
            manifest["hard_line_limit"] = args.hard_limit
        soft_limit, hard_limit = get_limits(manifest)
        _, shards_dir, _, _ = vault_paths(root)

        all_loose = discover_loose_shards(root, get_ignored_dirs(manifest))
        staged_keys = {t for t, e in manifest["targets"].items() if e["state"] == "STAGED"}
        loose = {t: items for t, items in all_loose.items() if t not in staged_keys}

        if not loose:
            print("No unparked loose .partN.* shards found in active tree.")
            return 0

        if args.targets:
            selected_keys: List[str] = []
            for q in args.targets:
                norm_q = q.replace("\\", "/").lstrip("./")
                if norm_q in staged_keys:
                    raise VaultError(f"Target '{norm_q}' is STAGED. Use 'commit' instead.")
                matches = [t for t in loose if t == norm_q or Path(t).name == norm_q or Path(t).stem == norm_q]
                if len(matches) != 1:
                    raise VaultError(f"Loose target '{q}' matched {len(matches)} shard group(s).")
                if matches[0] not in selected_keys:
                    selected_keys.append(matches[0])
        elif args.interactive:
            recs: List[Dict] = []
            for target_rel in sorted(loose.keys()):
                items = loose[target_rel]
                sh_info = []
                for idx, spath, _, _ in items:
                    raw = spath.read_bytes()
                    sh_info.append({
                        "index": idx,
                        "name": spath.name,
                        "lines": count_lines(raw),
                        "sha256": sha256_bytes(raw),
                        "exists": True,
                        "badge": "NEW",
                        "delta_lines": 0,
                    })
                mx = max((s["lines"] for s in sh_info), default=0)
                tot = sum(s["lines"] for s in sh_info)
                hlth = "OVER_HARD" if mx > hard_limit else ("SOFT_WARN" if mx > soft_limit else "OK")
                recs.append({
                    "target": target_rel,
                    "state": "LOOSE",
                    "shards": sh_info,
                    "shard_count": len(sh_info),
                    "max_lines": mx,
                    "total_lines": tot,
                    "health": hlth,
                    "diff_summary": "",
                    "diff_lines": [],
                    "diff_kind": "",
                })
            selected_keys = run_native_tui("STITCH // SELECT LOOSE SHARDS TO PARK", recs, soft_limit, hard_limit)
            if not selected_keys:
                print("Cancelled.")
                return 0
        else:
            selected_keys = sorted(loose.keys())

        warnings: List[str] = []
        existing_conflicts = [t for t in selected_keys if t in manifest["targets"]]
        if existing_conflicts and not args.force:
            raise VaultError(
                f"Targets already parked in vault ({', '.join(existing_conflicts)}). "
                f"Use 'stage'/'commit' to update them, or pass --force to replace vaulted shards."
            )

        validated_plan: List[
            Tuple[str, str, str, str, List[Tuple[int, Path, str, bytes, int, str]], bytes, bool, int]
        ] = []
        for target_rel in selected_keys:
            target_path = confine_path(root, root / target_rel)
            assert_not_self(target_path)
            if target_rel not in manifest["targets"] and target_path.exists() and not args.force:
                raise VaultError(
                    f"Untracked monolith already exists at '{target_rel}'. "
                    f"Remove it or pass --force to replace with stitched shards."
                )
            items = loose[target_rel]
            assert_contiguous_indices([idx for idx, _, _, _ in items], target_rel)
            origin_dir = Path(target_rel).parent.as_posix()
            if origin_dir == ".":
                origin_dir = ""
            stem = items[0][2]
            ext = items[0][3]
            shard_records: List[Tuple[int, Path, str, bytes, int, str]] = []
            payloads: List[Tuple[str, bytes]] = []
            total_lines = 0
            for index, shard_path, _, _ in items:
                rel = validate_relpath(posix_rel(shard_path, root))
                norm = normalize_shard_bytes(shard_path.read_bytes(), rel, allow_empty=False)
                lines = count_lines(norm)
                enforce_line_budget(rel, lines, soft_limit, hard_limit, args.allow_overflow, warnings)
                digest = sha256_bytes(norm)
                shard_records.append((index, shard_path, rel, norm, lines, digest))
                payloads.append((rel, norm))
                total_lines += lines
            assembled, executable = render_assembled_bytes(ext, payloads)
            validated_plan.append(
                (target_rel, origin_dir, stem, ext, shard_records, assembled, executable, total_lines)
            )

        for target_rel, origin_dir, stem, ext, shard_records, assembled, executable, total_lines in validated_plan:
            old_vault_paths = set()
            if target_rel in manifest["targets"]:
                old_vault_paths = {root / s["vault_relpath"] for s in manifest["targets"][target_rel]["shards"]}

            new_vault_paths: Set[Path] = set()
            manifest_shards: List[Dict] = []
            for index, _, origin_rel, norm, lines, digest in shard_records:
                vault_dest = confine_path(root, shards_dir / origin_rel)
                atomic_write_bytes(vault_dest, norm, readonly=True, verify_sha=digest)
                new_vault_paths.add(vault_dest)
                manifest_shards.append({
                    "index": index,
                    "lines": lines,
                    "origin_relpath": origin_rel,
                    "sha256": digest,
                    "vault_relpath": posix_rel(vault_dest, root),
                })

            new_sha = sha256_bytes(assembled)
            target_path = confine_path(root, root / target_rel)
            atomic_write_bytes(target_path, assembled, readonly=True, executable=executable, verify_sha=new_sha)

            manifest["targets"][target_rel] = {
                "ext": ext,
                "origin_dir": origin_dir,
                "shards": manifest_shards,
                "state": "PARKED",
                "stem": stem,
                "target_sha256": new_sha,
                "transient_sha256": None,
            }
            save_manifest(root, manifest)

            for _, shard_path, _, _, _, _ in shard_records:
                safe_unlink(shard_path)
            for stale_vp in old_vault_paths - new_vault_paths:
                safe_unlink(stale_vp)

            print(
                f"PARKED  {target_rel} ({len(manifest_shards)} shards, {total_lines} lines, "
                f"sha256={new_sha[:12]})"
            )

        prune_empty_dirs(shards_dir)
        for w in warnings:
            print(w, file=sys.stderr)
    return 0


def cmd_assemble(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=True)
        soft_limit, hard_limit = get_limits(manifest)
        warnings: List[str] = []

        if args.targets:
            selected = [resolve_target(manifest, t) for t in args.targets]
        elif args.interactive:
            selected = _pick_targets_interactively(root, manifest, "STITCH // SELECT TARGETS TO ASSEMBLE")
            if not selected:
                print("Cancelled.")
                return 0
        else:
            selected = sorted(manifest["targets"].keys())

        if not selected:
            print("Manifest contains no managed targets.")
            return 0

        for target_rel in selected:
            entry = manifest["targets"][target_rel]
            new_sha, total_lines = assemble_single_target(
                root,
                target_rel,
                entry,
                soft_limit,
                hard_limit,
                force=args.force,
                allow_overflow=args.allow_overflow,
                warnings=warnings,
            )
            save_manifest(root, manifest)
            tag = "TRANS  " if entry["state"] == "STAGED" else "BUILT  "
            print(f"{tag} {target_rel} ({total_lines} lines, sha256={new_sha[:12]})")

        for w in warnings:
            print(w, file=sys.stderr)
    return 0


def cmd_stage(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=True)
        if args.all:
            targets = sorted(t for t, e in manifest["targets"].items() if e["state"] == "PARKED")
            if not targets:
                print("No PARKED targets available to stage.")
                return 0
        elif args.targets:
            targets = [resolve_target(manifest, t) for t in args.targets]
        else:
            targets = _pick_targets_interactively(
                root, manifest, "STITCH // SELECT VAULT TARGETS TO STAGE", allowed_state="PARKED"
            )
            if not targets:
                return 0

        for line in stage_targets_impl(
            root,
            manifest,
            targets,
            force=args.force,
            insert_after=args.insert_after,
            insert_before=args.insert_before,
        ):
            print(line)
    return 0


def cmd_reorder(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=True)
        target_rel = resolve_target(manifest, args.target)
        order_spec: Optional[List[int]] = None
        if args.order is not None:
            try:
                order_spec = [int(tok.strip()) for tok in args.order.split(",") if tok.strip()]
            except ValueError as exc:
                raise VaultError(f"Invalid --order specification: {args.order!r}") from exc
        for line in reorder_staged_target_impl(
            root,
            manifest,
            target_rel,
            insert_after=args.insert_after,
            insert_before=args.insert_before,
            order_spec=order_spec,
            compact=args.compact,
        ):
            print(line)
    return 0


def cmd_clean(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=True)
        if args.all:
            targets = sorted(t for t, e in manifest["targets"].items() if e["state"] == "STAGED")
            if not targets:
                print("No STAGED targets to clean.")
                return 0
        elif args.targets:
            targets = [resolve_target(manifest, t) for t in args.targets]
        else:
            targets = _pick_targets_interactively(
                root, manifest, "STITCH // SELECT STAGED TARGETS TO CLEAN", allowed_state="STAGED"
            )
            if not targets:
                return 0

        for line in clean_targets_impl(root, manifest, targets, force=args.force):
            print(line)
    return 0


def cmd_commit(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=True)
        if args.all:
            targets = sorted(t for t, e in manifest["targets"].items() if e["state"] == "STAGED")
            if not targets:
                print("No STAGED targets to commit.")
                return 0
        elif args.targets:
            targets = [resolve_target(manifest, t) for t in args.targets]
        else:
            targets = _pick_targets_interactively(
                root, manifest, "STITCH // SELECT STAGED TARGETS TO COMMIT", allowed_state="STAGED"
            )
            if not targets:
                return 0

        logs, warnings = commit_targets_impl(
            root, manifest, targets, force=args.force, allow_overflow=args.allow_overflow
        )
        for line in logs:
            print(line)
        for w in warnings:
            print(w, file=sys.stderr)
    return 0


def cmd_abort(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=True)
        if args.all:
            targets = sorted(t for t, e in manifest["targets"].items() if e["state"] == "STAGED")
            if not targets:
                print("No STAGED targets to abort.")
                return 0
        elif args.targets:
            targets = [resolve_target(manifest, t) for t in args.targets]
        else:
            targets = _pick_targets_interactively(
                root, manifest, "STITCH // SELECT STAGED TARGETS TO ABORT", allowed_state="STAGED"
            )
            if not targets:
                return 0

        for line in abort_targets_impl(root, manifest, targets):
            print(line)
    return 0


def cmd_eject(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=True)
        targets = [resolve_target(manifest, t) for t in args.targets]
        for line in eject_targets_impl(root, manifest, targets, force=args.force):
            print(line)
    return 0


def cmd_recover(args: argparse.Namespace, root: Path) -> int:
    with VaultLock(root):
        manifest = load_manifest(root, required=True)
        for line in recover_vault_impl(root, manifest):
            print(line)
    return 0


def cmd_verify(args: argparse.Namespace, root: Path) -> int:
    manifest = load_manifest(root, required=True)
    soft_limit, hard_limit = get_limits(manifest)
    errors, warnings, shard_count = verify_vault_impl(
        root, manifest, strict=args.strict, allow_overflow=args.allow_overflow
    )
    if args.json:
        print(json.dumps({
            "passed": len(errors) == 0,
            "targets": len(manifest["targets"]),
            "shards": shard_count,
            "soft_limit": soft_limit,
            "hard_limit": hard_limit,
            "errors": errors,
            "warnings": warnings,
        }, indent=2))
        return 0 if not errors else 1

    for w in warnings:
        print(w, file=sys.stderr)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        print(f"Gate 0 FAILED ({len(errors)} error(s)).", file=sys.stderr)
        return 1

    print(
        f"Gate 0 PASSED ({len(manifest['targets'])} target(s), "
        f"{shard_count} shard(s), soft={soft_limit}, hard={hard_limit})."
    )
    return 0


def cmd_status(args: argparse.Namespace, root: Path) -> int:
    manifest = load_manifest(root, required=False)
    soft_limit, hard_limit = get_limits(manifest)
    targets = manifest["targets"]
    loose = discover_loose_shards(root, get_ignored_dirs(manifest))
    records = [
        inspect_target_health(root, target_rel, entry, soft_limit, hard_limit)
        for target_rel, entry in sorted(targets.items())
    ]
    untracked_loose = sorted(t for t in loose if t not in targets)

    if args.json:
        compact_recs = [
            {k: v for k, v in rec.items() if k != "diff_lines"}
            for rec in records
        ]
        print(json.dumps({
            "soft_limit": soft_limit,
            "hard_limit": hard_limit,
            "targets": compact_recs,
            "untracked_loose": untracked_loose,
        }, indent=2))
        return 0

    if not targets:
        print("Vault is empty.")
        if loose:
            print(f"Unparked loose shard groups detected: {len(loose)} (run 'park').")
        return 0

    print(f"{'TARGET':<36} {'STATE':<7} {'SHARDS':>6} {'MAX_LN':>6} {'TOT_LN':>7} {'STATUS'}")
    print("-" * 86)
    for rec in records:
        note = f"  ({rec['diff_summary']})" if rec["diff_summary"] else ""
        print(
            f"{rec['target']:<36} {rec['state']:<7} {rec['shard_count']:>6} "
            f"{rec['max_lines']:>6} {rec['total_lines']:>7} {rec['health']}{note}"
        )

    if untracked_loose:
        print(f"\nUnparked shard groups outside vault: {', '.join(untracked_loose)}")
    return 0


def cmd_ui(args: argparse.Namespace, root: Path) -> int:
    manifest = load_manifest(root, required=True)
    soft_limit, hard_limit = get_limits(manifest)
    recs = [
        inspect_target_health(root, t, e, soft_limit, hard_limit)
        for t, e in sorted(manifest["targets"].items())
    ]
    if not recs:
        print("Vault is empty. Run 'park' first.")
        return 0
    ctx = {"root": root, "manifest": manifest}
    run_native_tui(f"STITCH VAULT // {root.name}", recs, soft_limit, hard_limit, workbench_ctx=ctx)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stitch.py",
        description="Atomic Shard Vault, In-Memory Parity Verifier, and Native Interactive Workbench.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root directory (auto-detected via .vault/manifest.json if omitted).",
    )
    sub = parser.add_subparsers(dest="command")

    p_park = sub.add_parser("park", help="Validate and move loose .partN.* shards into .vault/ and assemble.")
    p_park.add_argument("targets", nargs="*", help="Optional target(s) to park (default: all non-staged loose groups).")
    p_park.add_argument("-i", "--interactive", action="store_true", help="Choose loose shard groups in native TUI.")
    p_park.add_argument("--force", action="store_true", help="Replace already-parked shards or untracked monolith.")
    p_park.add_argument("--allow-overflow", action="store_true", help="Permit shards over hard ceiling.")
    p_park.add_argument("--soft-limit", type=int, default=None, help="Set manifest soft line limit.")
    p_park.add_argument("--hard-limit", type=int, default=None, help="Set manifest hard line ceiling.")

    p_asm = sub.add_parser("assemble", help="Materialize read-only monoliths from vaulted or staged shards.")
    p_asm.add_argument("targets", nargs="*", help="Optional target(s) to assemble (default: all).")
    p_asm.add_argument("-i", "--interactive", action="store_true", help="Select target(s) in native TUI.")
    p_asm.add_argument("--force", action="store_true", help="Overwrite drifted target artifacts.")
    p_asm.add_argument("--allow-overflow", action="store_true", help="Permit shards over hard ceiling.")

    p_stage = sub.add_parser("stage", help="Verify in-memory parity, delete upstream monolith, and restore editable shards.")
    p_stage.add_argument("targets", nargs="*", help="Target path(s), filename(s), or stem(s).")
    p_stage.add_argument("--all", action="store_true", help="Stage all currently parked targets.")
    p_stage.add_argument("--force", action="store_true", help="Ignore drift or missing monolith on stage.")
    p_stage.add_argument("--insert-after", type=int, default=None, help="Shift parts > K up and open blank part(K+1).")
    p_stage.add_argument("--insert-before", type=int, default=None, help="Shift parts >= K up and open blank partK.")

    p_reord = sub.add_parser("reorder", help="Two-phase collision-free renumbering on a STAGED target.")
    p_reord.add_argument("target", help="STAGED target path, filename, or stem.")
    p_reord.add_argument("--insert-after", type=int, default=None, help="Insert blank shard after index K (0..N).")
    p_reord.add_argument("--insert-before", type=int, default=None, help="Insert blank shard before index K (1..N+1).")
    p_reord.add_argument("--order", type=str, default=None, help="Comma-separated permutation of existing indices (e.g. 1,3,2).")
    p_reord.add_argument("--compact", action="store_true", help="Renumber existing shards contiguously to 1..N.")

    p_clean = sub.add_parser("clean", help="Remove verified transient monoliths from STAGED targets.")
    p_clean.add_argument("targets", nargs="*", help="STAGED target path(s), filename(s), or stem(s).")
    p_clean.add_argument("--all", action="store_true", help="Clean all STAGED targets.")
    p_clean.add_argument("--force", action="store_true", help="Remove monolith even if modified on disk.")

    p_commit = sub.add_parser("commit", help="Validate 1..N UTF-8/LF shards, re-park, and re-assemble.")
    p_commit.add_argument("targets", nargs="*", help="Target path(s), filename(s), or stem(s).")
    p_commit.add_argument("--all", action="store_true", help="Commit all currently staged targets.")
    p_commit.add_argument("--force", action="store_true", help="Overwrite drifted transient monolith.")
    p_commit.add_argument("--allow-overflow", action="store_true", help="Permit shards over hard ceiling.")

    p_abort = sub.add_parser("abort", help="Discard staged edits/reorders and restore pre-stage snapshot.")
    p_abort.add_argument("targets", nargs="*", help="Target path(s), filename(s), or stem(s).")
    p_abort.add_argument("--all", action="store_true", help="Abort all currently staged targets.")

    p_eject = sub.add_parser("eject", help="Materialize pure writable monolith (no banners) and remove from vault.")
    p_eject.add_argument("targets", nargs="+", help="Target path(s), filename(s), or stem(s).")
    p_eject.add_argument("--force", action="store_true", help="Ignore drift before ejecting.")

    sub.add_parser("recover", help="Reconcile interrupted transactions cleanly from manifest ground truth.")

    p_ver = sub.add_parser("verify", help="Gate 0 check: zero staged/orphan/snapshot residue, full in-memory parity.")
    p_ver.add_argument("--strict", action="store_true", help="Fail if any shard exceeds soft limit.")
    p_ver.add_argument("--allow-overflow", action="store_true", help="Permit shards over hard ceiling.")
    p_ver.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    p_stat = sub.add_parser("status", help="Display vault state, in-memory parity health, and diff summaries.")
    p_stat.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    sub.add_parser("ui", help="Launch interactive shard vault & live diff workbench.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = (args.root if args.root is not None else default_root()).resolve()

    if args.command is None:
        args.command = "assemble"
        args.targets = []
        args.interactive = False
        args.force = False
        args.allow_overflow = False

    dispatch = {
        "park": cmd_park,
        "assemble": cmd_assemble,
        "stage": cmd_stage,
        "reorder": cmd_reorder,
        "clean": cmd_clean,
        "commit": cmd_commit,
        "abort": cmd_abort,
        "eject": cmd_eject,
        "recover": cmd_recover,
        "verify": cmd_verify,
        "status": cmd_status,
        "ui": cmd_ui,
    }
    try:
        return dispatch[args.command](args, root)
    except VaultError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())