#!/usr/bin/env python3
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


DEFAULT_OUT_DIR = "PocketFiles"
DEFAULT_PACK_DIR = "PocketFiles_Pack"
MANIFEST_NAME = ".pocket_manifest.json"

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".vs",
    ".idea",
    ".claude",
    ".cargo",
    ".toolchain",
    ".toolchains",
    ".dist_staging",
    ".venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".next",
    ".nuxt",
    ".cache",
    ".parcel-cache",
    ".turbo",
    ".gradle",
    "__pycache__",
    "node_modules",
    "target",
    "dist",
    "build",
    "out",
    "venv",
    "env",
    "_DirectBoxX",
    "Conducted_context",
    DEFAULT_OUT_DIR,
    DEFAULT_PACK_DIR,
})

BINARY_EXTENSIONS: frozenset[str] = frozenset({
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst", ".7z", ".rar",
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib", ".exe", ".bin",
    ".elf", ".o", ".obj", ".a", ".lib", ".pdb", ".wasm", ".img", ".iso",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tiff",
    ".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a", ".opus",
    ".mp4", ".mkv", ".mov", ".avi", ".webm",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".sqlite", ".sqlite3", ".db", ".parquet", ".feather", ".npz", ".npy",
    ".pt", ".pth", ".onnx", ".safetensors", ".gguf", ".rpf", ".dds", ".dxil",
})

LANG_BY_EXT: dict[str, str] = {
    ".rs": "rust",
    ".py": "python", ".pyi": "python",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".cu": "cuda", ".cuh": "cuda",
    ".hlsl": "hlsl", ".hlsli": "hlsl", ".glsl": "glsl", ".wgsl": "wgsl",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "jsx",
    ".ts": "typescript", ".tsx": "tsx",
    ".json": "json", ".jsonc": "json",
    ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".ini": "ini",
    ".md": "markdown", ".rst": "rst", ".txt": "text",
    ".ps1": "powershell", ".cmd": "bat", ".bat": "bat",
    ".sh": "bash", ".bash": "bash", ".zsh": "zsh",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss",
    ".s": "asm", ".S": "asm", ".asm": "asm",
    ".go": "go", ".java": "java", ".kt": "kotlin", ".sql": "sql",
    ".cmake": "cmake", ".ninja": "ninja", ".mk": "makefile", ".svg": "xml",
}

TOKEN_SPLIT_RE = re.compile(
    r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+(?:\.\d+)?|[^\w\s]|\s+"
)
BACKTICK_RUN_RE = re.compile(r"`+")
WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_]")
PAYLOAD_HDR_RE = re.compile(
    r"^### \[(\d+\.\d+)\] (.+)\n- \*\*SHA-256\*\*: ([0-9a-f]{64}) \| \*\*Disk-SHA-256\*\*: ([0-9a-f]{64})"
    r" \| \*\*Encoding\*\*: ([^|]+) \| \*\*Bytes\*\*: (\d+) \| \*\*Lines\*\*: (\d+)"
    r" \| \*\*Fence\*\*: (\d+) \| \*\*EOF-NL\*\*: (yes|no)\n\n",
    re.M,
)


@dataclass(frozen=True)
class IgnoreRule:
    base_dir: Path
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool


def _gitignore_glob_to_regex(pat: str) -> str:
    out: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        if pat.startswith("/**/", i):
            out.append("(?:/|/.+/)")
            i += 4
        elif i == 0 and pat.startswith("**/"):
            out.append("(?:.+/)?")
            i += 3
        elif pat.endswith("/**") and i == n - 3:
            out.append("/.*")
            i += 3
        elif pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        elif pat[i] == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j < n:
                body = pat[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = j + 1
            else:
                out.append(r"\[")
                i += 1
        elif pat[i] == "\\" and i + 1 < n:
            out.append(re.escape(pat[i + 1]))
            i += 2
        else:
            out.append(re.escape(pat[i]))
            i += 1
    return "".join(out)


class IgnoreAutomaton:
    def __init__(self, root: Path, extra_patterns: Iterable[str]) -> None:
        self.root = root
        self.rules: list[IgnoreRule] = []
        self._seed_ancestors(root)
        for pat in extra_patterns:
            rule = self._compile(root, pat)
            if rule is not None:
                self.rules.append(rule)

    def _seed_ancestors(self, start: Path) -> None:
        chain: list[Path] = []
        cur = start
        while True:
            chain.append(cur)
            if (cur / ".git").exists() or cur.parent == cur:
                break
            cur = cur.parent
        for directory in reversed(chain):
            if directory != start:
                self.load_dir(directory)

    def load_dir(self, directory: Path) -> None:
        for fname in (".gitignore", ".ignore"):
            fpath = directory / fname
            if fpath.is_file() and not fpath.is_symlink():
                try:
                    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                for raw in lines:
                    rule = self._compile(directory, raw)
                    if rule is not None:
                        self.rules.append(rule)

    @staticmethod
    def _compile(base_dir: Path, raw_line: str) -> IgnoreRule | None:
        line = raw_line.rstrip("\r\n")
        if not line:
            return None
        while line.endswith(" ") and not line.endswith(r"\ "):
            line = line[:-1]
        line = line.replace(r"\ ", " ")
        if not line or line.startswith("#"):
            return None
        if line.startswith(r"\#") or line.startswith(r"\!"):
            line = line[1:]
            negated = False
        elif line.startswith("!"):
            negated = True
            line = line[1:]
        else:
            negated = False
        if not line:
            return None
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            return None
        if line.startswith("/"):
            anchored = True
            line = line.lstrip("/")
        else:
            anchored = "/" in line
        rx_body = _gitignore_glob_to_regex(line)
        prefix = "^" if anchored else "(?:^|.*/)"
        return IgnoreRule(
            base_dir=base_dir,
            regex=re.compile(f"{prefix}{rx_body}$"),
            negated=negated,
            dir_only=dir_only,
        )

    def is_ignored(self, candidate: Path, is_dir: bool) -> bool:
        ignored = False
        for rule in self.rules:
            if rule.dir_only and not is_dir:
                continue
            try:
                rel = candidate.relative_to(rule.base_dir).as_posix()
            except ValueError:
                continue
            if rel and rule.regex.search(rel) is not None:
                ignored = not rule.negated
        return ignored


def estimate_bpe_tokens(text: str) -> int:
    if not text:
        return 1
    count = 0
    for m in TOKEN_SPLIT_RE.finditer(text):
        tok = m.group(0)
        c0 = tok[0]
        if c0.isspace():
            count += max(0, tok.count("\n"))
        elif c0.isalnum():
            count += max(1, (len(tok) + 3) // 4)
        else:
            count += 1
    return max(1, count)


def longest_backtick_run(text: str) -> int:
    best = 0
    for m in BACKTICK_RUN_RE.finditer(text):
        run = len(m.group(0))
        if run > best:
            best = run
    return best


def detect_language(path: Path) -> str:
    if path.name in ("Makefile", "GNUmakefile"):
        return "makefile"
    if path.name == "CMakeLists.txt":
        return "cmake"
    ext = path.suffix
    return LANG_BY_EXT.get(ext) or LANG_BY_EXT.get(ext.lower(), "text")


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def safe_remove_dir(target: Path, anchor_root: Path) -> bool:
    if target.is_symlink():
        raise RuntimeError(f"Refusing to remove symlinked directory: {target}")
    if not target.exists():
        return False
    if not target.is_dir():
        raise RuntimeError(f"Target exists and is not a directory: {target}")
    res_target = target.resolve()
    res_root = anchor_root.resolve()
    if (
        res_target == Path(res_target.anchor)
        or res_target == res_root
        or res_root.is_relative_to(res_target)
    ):
        raise RuntimeError(f"Refusing unsafe directory removal: {res_target}")
    if sys.version_info >= (3, 12):
        def _onexc(func: Callable, path_str: str, _exc: BaseException) -> None:
            os.chmod(path_str, stat.S_IWRITE | stat.S_IREAD)
            func(path_str)
        shutil.rmtree(res_target, onexc=_onexc)
    else:
        def _onerror(func: Callable, path_str: str, _exc_info: tuple) -> None:
            os.chmod(path_str, stat.S_IWRITE | stat.S_IREAD)
            func(path_str)
        shutil.rmtree(res_target, onerror=_onerror)
    return True


def prune_empty_parents(path: Path, stop_dir: Path) -> None:
    cur = path.parent
    res_stop = stop_dir.resolve()
    while cur.exists():
        try:
            res_cur = cur.resolve()
        except OSError:
            break
        if res_cur == res_stop or not res_cur.is_relative_to(res_stop):
            break
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def validate_output_paths(root: Path, out_dir: Path, pack_dir: Path, do_pack: bool) -> None:
    for label, cand in (("--out", out_dir), ("--pack-out", pack_dir)):
        if cand == Path(cand.anchor) or cand == root or root.is_relative_to(cand):
            raise SystemExit(f"Unsafe {label} path: {cand}")
    if do_pack and (
        pack_dir == out_dir
        or pack_dir.is_relative_to(out_dir)
        or out_dir.is_relative_to(pack_dir)
    ):
        raise SystemExit(
            f"--pack-out ({pack_dir}) and --out ({out_dir}) must not overlap."
        )


def normalize_rel(raw: str) -> str:
    s = raw.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.lstrip("/")


def discover_repo_files(
    root: Path,
    out_dir: Path,
    pack_dir: Path,
    self_path: Path,
    extra_excludes: list[str],
    respect_gitignore: bool,
) -> list[tuple[str, Path]]:
    automaton = IgnoreAutomaton(root, extra_excludes) if respect_gitignore else None
    excluded_dirs = {out_dir.resolve(), pack_dir.resolve()}
    try:
        st = self_path.stat()
        self_id: tuple[int, int] | None = (st.st_dev, st.st_ino)
    except OSError:
        self_id = None
    res_self = self_path.resolve()

    discovered: list[tuple[str, Path]] = []
    for cur_root, dirs, filenames in os.walk(root, topdown=True, followlinks=False):
        cur_path = Path(cur_root)
        if automaton is not None:
            automaton.load_dir(cur_path)
        rel_cur = "." if cur_path == root else cur_path.relative_to(root).as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirs):
            dpath = cur_path / dname
            if dpath.is_symlink():
                continue
            try:
                res_d = dpath.resolve()
            except OSError:
                continue
            if res_d in excluded_dirs or not res_d.is_relative_to(root):
                continue
            if dname in DEFAULT_IGNORE_DIRS:
                continue
            if automaton is not None and automaton.is_ignored(dpath, is_dir=True):
                continue
            kept_dirs.append(dname)
        dirs[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = cur_path / fname
            if fpath.is_symlink():
                continue
            try:
                fstat = fpath.stat()
                res_f = fpath.resolve()
            except OSError:
                continue
            if not res_f.is_relative_to(root):
                continue
            if res_f == res_self or (
                self_id is not None
                and self_id[1] != 0
                and (fstat.st_dev, fstat.st_ino) == self_id
            ):
                continue
            if automaton is not None and automaton.is_ignored(fpath, is_dir=False):
                continue
            rel_posix = fname if rel_cur == "." else f"{rel_cur}/{fname}"
            discovered.append((rel_posix, fpath))

    discovered.sort(key=lambda item: item[0])
    return discovered


def expand_file_specs(raw_specs: list[str], root: Path) -> list[str]:
    out: list[str] = []
    for item in raw_specs:
        if item.startswith("@") and len(item) > 1:
            list_path = Path(item[1:])
            if not list_path.is_absolute():
                cand = root / list_path
                if cand.is_file():
                    list_path = cand
            if not list_path.is_file():
                raise SystemExit(f"File list not found: {item[1:]}")
            for line in list_path.read_text(encoding="utf-8", errors="replace").splitlines():
                cleaned = line.strip()
                if cleaned and not cleaned.startswith("#"):
                    out.append(cleaned)
        else:
            out.append(item)
    return out


def resolve_specs_against(
    specs: list[str],
    candidates: list[tuple[str, Path]],
    direct_root: Path | None,
    ext_filter: set[str],
    reason_prefix: str,
) -> tuple[dict[str, tuple[Path, list[str]]], list[str], list[tuple[str, list[str]]]]:
    matched: dict[str, tuple[Path, list[str]]] = {}
    missing: list[str] = []
    ambiguous: list[tuple[str, list[str]]] = []

    exact_map = {rel: path for rel, path in candidates}
    lower_map: dict[str, list[str]] = {}
    for rel, _ in candidates:
        lower_map.setdefault(rel.lower(), []).append(rel)

    def _add(rel: str, path: Path, reason: str) -> None:
        if rel not in matched:
            matched[rel] = (path, [reason])
        elif reason not in matched[rel][1]:
            matched[rel][1].append(reason)

    for raw in specs:
        norm = normalize_rel(raw)
        if not norm:
            continue
        reason = f"{reason_prefix}:{norm}"
        is_glob = any(ch in norm for ch in "*?[")
        if is_glob:
            hits = [
                (rel, path)
                for rel, path in candidates
                if fnmatch.fnmatchcase(rel, norm)
                and (not ext_filter or path.suffix.lower() in ext_filter)
            ]
            if not hits:
                missing.append(raw)
            else:
                for rel, path in hits:
                    _add(rel, path, reason)
            continue

        if norm in exact_map:
            _add(norm, exact_map[norm], reason)
            continue

        if direct_root is not None:
            direct = direct_root / norm
            if direct.is_file() and not direct.is_symlink():
                res_direct = direct.resolve()
                if res_direct.is_relative_to(direct_root):
                    rel = res_direct.relative_to(direct_root).as_posix()
                    _add(rel, res_direct, reason)
                    continue

        if os.name == "nt" and norm.lower() in lower_map and len(lower_map[norm.lower()]) == 1:
            rel = lower_map[norm.lower()][0]
            _add(rel, exact_map[rel], reason)
            continue

        suffix = "/" + norm
        suffix_hits = [rel for rel, _ in candidates if rel.endswith(suffix)]
        if len(suffix_hits) == 1:
            rel = suffix_hits[0]
            _add(rel, exact_map[rel], reason)
            continue
        if len(suffix_hits) > 1:
            ambiguous.append((raw, suffix_hits))
            continue

        if "/" not in norm:
            base_hits = [rel for rel, _ in candidates if rel.rsplit("/", 1)[-1] == norm]
            if len(base_hits) == 1:
                rel = base_hits[0]
                _add(rel, exact_map[rel], reason)
                continue
            if len(base_hits) > 1:
                ambiguous.append((raw, base_hits))
                continue

        missing.append(raw)

    return matched, missing, ambiguous


def compile_string_matchers(
    patterns: list[str],
    whole_word: bool,
    use_regex: bool,
) -> list[tuple[str, bytes | None, re.Pattern[str] | None]]:
    compiled: list[tuple[str, bytes | None, re.Pattern[str] | None]] = []
    for pat in patterns:
        if use_regex:
            try:
                rx = re.compile(pat)
            except re.error as exc:
                raise SystemExit(f"Invalid regular expression {pat!r}: {exc}") from exc
            compiled.append((pat, None, rx))
        elif whole_word:
            esc = re.escape(pat)
            if pat and WORD_CHAR_RE.match(pat[0]):
                esc = r"(?<![A-Za-z0-9_])" + esc
            if pat and WORD_CHAR_RE.match(pat[-1]):
                esc = esc + r"(?![A-Za-z0-9_])"
            compiled.append((pat, None, re.compile(esc)))
        else:
            compiled.append((pat, pat.encode("utf-8"), None))
    return compiled


def decode_text_strict(raw: bytes) -> tuple[str, str] | None:
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        if raw:
            ctrl = sum(1 for b in raw if b < 32 and b not in (9, 10, 12, 13))
            if (ctrl / len(raw)) > 0.02:
                return None
        return raw.decode("latin-1"), "latin-1->utf-8"


def match_string_specs(
    patterns: list[str],
    repo_files: list[tuple[str, Path]],
    ext_filter: set[str],
    max_bytes: int,
    match_all: bool,
    whole_word: bool,
    use_regex: bool,
) -> tuple[dict[str, tuple[Path, list[str]]], dict[str, int], int]:
    matchers = compile_string_matchers(patterns, whole_word=whole_word, use_regex=use_regex)
    hits_by_pattern: dict[str, int] = {pat: 0 for pat in patterns}
    matched: dict[str, tuple[Path, list[str]]] = {}
    scanned_text = 0

    for rel, path in repo_files:
        if ext_filter and path.suffix.lower() not in ext_filter:
            continue
        if path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > max_bytes:
            continue
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue

        is_utf8 = True
        try:
            decoded_text = raw.decode("utf-8")
        except UnicodeDecodeError:
            is_utf8 = False
            if raw:
                ctrl = sum(1 for b in raw if b < 32 and b not in (9, 10, 12, 13))
                if (ctrl / len(raw)) > 0.02:
                    continue
            decoded_text = raw.decode("latin-1")

        scanned_text += 1
        file_hits: list[str] = []
        for pat, raw_needle, rx in matchers:
            found = False
            if raw_needle is not None and is_utf8:
                found = raw_needle in raw
            elif raw_needle is not None:
                found = pat in decoded_text
            elif rx is not None:
                found = rx.search(decoded_text) is not None
            if found:
                file_hits.append(pat)
            elif match_all:
                file_hits.clear()
                break

        if file_hits and (not match_all or len(file_hits) == len(matchers)):
            for pat in file_hits:
                hits_by_pattern[pat] += 1
            reasons = [f"string:{pat}" for pat in file_hits]
            matched[rel] = (path, reasons)

    return matched, hits_by_pattern, scanned_text


def load_manifest(out_dir: Path) -> dict[str, dict]:
    mpath = out_dir / MANIFEST_NAME
    if not mpath.is_file():
        return {}
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    files = data.get("files")
    return files if isinstance(files, dict) else {}


def save_manifest(out_dir: Path, root: Path, entries: dict[str, dict]) -> None:
    live = {
        rel: info
        for rel, info in sorted(entries.items())
        if (out_dir / rel).is_file()
    }
    payload = {
        "root": str(root),
        "file_count": len(live),
        "files": live,
    }
    (out_dir / MANIFEST_NAME).write_bytes(
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )


def collect_pocket_files(out_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not out_dir.is_dir():
        return found
    for cur_root, dirs, filenames in os.walk(out_dir, topdown=True, followlinks=False):
        cur_path = Path(cur_root)
        dirs[:] = sorted(d for d in dirs if not (cur_path / d).is_symlink())
        rel_cur = "." if cur_path == out_dir else cur_path.relative_to(out_dir).as_posix()
        for fname in sorted(filenames):
            if rel_cur == "." and fname == MANIFEST_NAME:
                continue
            fpath = cur_path / fname
            if fpath.is_symlink():
                continue
            rel = fname if rel_cur == "." else f"{rel_cur}/{fname}"
            found[rel] = fpath
    return found


def drop_from_pocket(
    root: Path,
    out_dir: Path,
    drop_specs: list[str],
    dry_run: bool,
) -> tuple[list[str], list[str], list[tuple[str, list[str]]]]:
    pocket_map = collect_pocket_files(out_dir)
    candidates = sorted(pocket_map.items())
    expanded = expand_file_specs(drop_specs, root)
    matched, missing, ambiguous = resolve_specs_against(
        specs=expanded,
        candidates=candidates,
        direct_root=None,
        ext_filter=set(),
        reason_prefix="drop",
    )
    dropped = sorted(matched.keys())
    if dropped and not dry_run:
        manifest = load_manifest(out_dir)
        for rel in dropped:
            dst = out_dir / rel
            if dst.is_file():
                dst.unlink()
                prune_empty_parents(dst, out_dir)
            manifest.pop(rel, None)
        if out_dir.is_dir():
            save_manifest(out_dir, root, manifest)
    return dropped, missing, ambiguous


def sync_pocket(
    root: Path,
    out_dir: Path,
    prune_missing: bool,
    dry_run: bool,
) -> tuple[dict[str, Path], int, int, list[str]]:
    pocket_map = collect_pocket_files(out_dir)
    manifest = load_manifest(out_dir) if out_dir.is_dir() else {}
    effective_map: dict[str, Path] = {}
    updated = 0
    unchanged = 0
    missing_in_root: list[str] = []

    for rel in sorted(pocket_map.keys()):
        dst = pocket_map[rel]
        src = root / rel
        if not src.is_file() or src.is_symlink():
            missing_in_root.append(rel)
            if prune_missing:
                if not dry_run:
                    dst.unlink()
                    prune_empty_parents(dst, out_dir)
                    manifest.pop(rel, None)
            else:
                effective_map[rel] = dst
            continue

        res_src = src.resolve()
        if not res_src.is_relative_to(root):
            missing_in_root.append(rel)
            effective_map[rel] = dst
            continue

        src_size, src_sha = sha256_file(res_src)
        dst_size, dst_sha = sha256_file(dst)
        if src_size == dst_size and src_sha == dst_sha:
            unchanged += 1
            effective_map[rel] = dst
        else:
            updated += 1
            if not dry_run:
                shutil.copy2(res_src, dst)
                effective_map[rel] = dst
            else:
                effective_map[rel] = res_src

        prev = manifest.get(rel, {})
        manifest[rel] = {
            "bytes": src_size,
            "sha256": src_sha,
            "reasons": prev.get("reasons", ["synced"]),
        }

    if not dry_run and out_dir.is_dir():
        save_manifest(out_dir, root, manifest)

    return effective_map, updated, unchanged, missing_in_root


def materialize_pocket(
    root: Path,
    out_dir: Path,
    gathered: dict[str, tuple[Path, list[str]]],
    dry_run: bool,
) -> tuple[int, int]:
    existing_manifest = load_manifest(out_dir) if out_dir.is_dir() else {}
    copied = 0
    unchanged = 0

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    for rel in sorted(gathered.keys()):
        src_path, reasons = gathered[rel]
        dst_path = out_dir / rel
        src_size, src_sha = sha256_file(src_path)

        same = False
        if dst_path.is_file():
            try:
                dst_size, dst_sha = sha256_file(dst_path)
                same = dst_size == src_size and dst_sha == src_sha
            except OSError:
                same = False

        if same:
            unchanged += 1
        else:
            copied += 1
            if not dry_run:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst_path)

        prev = existing_manifest.get(rel, {})
        merged_reasons = sorted(set(prev.get("reasons", [])) | set(reasons))
        existing_manifest[rel] = {
            "bytes": src_size,
            "sha256": src_sha,
            "reasons": merged_reasons,
        }

    if not dry_run:
        save_manifest(out_dir, root, existing_manifest)

    return copied, unchanged


def print_pocket_status(root: Path, out_dir: Path) -> None:
    pocket_map = collect_pocket_files(out_dir)
    if not pocket_map:
        print(f"Pocket status ({out_dir}): empty")
        return

    manifest = load_manifest(out_dir)
    total_bytes = 0
    total_tokens = 0
    stale_count = 0
    missing_count = 0
    rows: list[str] = []

    for rel in sorted(pocket_map.keys()):
        dst = pocket_map[rel]
        raw = dst.read_bytes()
        dst_sha = hashlib.sha256(raw).hexdigest()
        total_bytes += len(raw)
        decoded = None if dst.suffix.lower() in BINARY_EXTENSIONS else decode_text_strict(raw)
        toks = estimate_bpe_tokens(decoded[0]) if decoded is not None else 0
        total_tokens += toks

        src = root / rel
        if not src.is_file() or src.is_symlink():
            state = "missing-in-root"
            missing_count += 1
        else:
            _, src_sha = sha256_file(src)
            if src_sha == dst_sha:
                state = "fresh"
            else:
                state = "stale"
                stale_count += 1

        info = manifest.get(rel)
        reasons = ", ".join(info.get("reasons", [])) if isinstance(info, dict) else "untracked"
        tok_str = f"~{toks}" if decoded is not None else "binary"
        rows.append(f"  [{state:<15}] {rel:<48} {len(raw):>8} B  {tok_str:>8} tok  ({reasons})")

    print(
        f"Pocket status ({out_dir}): {len(pocket_map)} file(s), {total_bytes} B, ~{total_tokens} tokens "
        f"| stale={stale_count} missing-in-root={missing_count}"
    )
    for row in rows:
        print(row)


@dataclass
class TextItem:
    rel_posix: str
    lang: str
    byte_len: int
    line_count: int
    disk_sha256: str
    utf8_sha256: str
    encoding_note: str
    text: str
    has_eof_nl: bool
    fence_len: int
    tokens: int
    pack_bytes: int
    pack_tokens: int


@dataclass
class BinaryItem:
    rel_posix: str
    byte_len: int
    magic_hex: str
    sha256: str


@dataclass
class PackSpec:
    index: int
    slug: str
    filename: str
    scope_lca: str
    items: list[TextItem] = field(default_factory=list)


def load_items_from_paths(
    rel_to_path: dict[str, Path],
) -> tuple[list[TextItem], list[BinaryItem]]:
    text_items: list[TextItem] = []
    binary_items: list[BinaryItem] = []

    for rel in sorted(rel_to_path.keys()):
        fpath = rel_to_path[rel]
        raw = fpath.read_bytes()
        disk_sha = hashlib.sha256(raw).hexdigest()
        decoded = None if fpath.suffix.lower() in BINARY_EXTENSIONS else decode_text_strict(raw)
        if decoded is None:
            binary_items.append(
                BinaryItem(
                    rel_posix=rel,
                    byte_len=len(raw),
                    magic_hex=raw[:8].hex() or "empty",
                    sha256=disk_sha,
                )
            )
            continue

        text, enc_note = decoded
        utf8_bytes = raw if enc_note == "utf-8" else text.encode("utf-8")
        utf8_sha = disk_sha if enc_note == "utf-8" else hashlib.sha256(utf8_bytes).hexdigest()
        lang = detect_language(fpath)
        line_count = text.count("\n") + (0 if not text or text.endswith("\n") else 1)
        has_eof_nl = text.endswith("\n")
        fence_len = max(3, longest_backtick_run(text) + 1)
        toks = estimate_bpe_tokens(text)

        header_overhead = len(rel.encode("utf-8")) + 230 + (2 * fence_len) + len(lang)
        manifest_row_overhead = len(rel.encode("utf-8")) + 120
        pack_bytes = len(utf8_bytes) + (0 if has_eof_nl else 1) + header_overhead + manifest_row_overhead
        pack_tokens = toks + 48

        text_items.append(
            TextItem(
                rel_posix=rel,
                lang=lang,
                byte_len=len(raw),
                line_count=line_count,
                disk_sha256=disk_sha,
                utf8_sha256=utf8_sha,
                encoding_note=enc_note,
                text=text,
                has_eof_nl=has_eof_nl,
                fence_len=fence_len,
                tokens=toks,
                pack_bytes=pack_bytes,
                pack_tokens=pack_tokens,
            )
        )

    return text_items, binary_items


def _greedy_contiguous_segments(
    b_weights: list[int],
    t_weights: list[int],
    cap_b: float,
    cap_t: float,
) -> list[tuple[int, int]] | None:
    segs: list[tuple[int, int]] = []
    n = len(b_weights)
    i = 0
    while i < n:
        if b_weights[i] > cap_b + 1e-9 or t_weights[i] > cap_t + 1e-9:
            return None
        sb = b_weights[i]
        st = t_weights[i]
        j = i + 1
        while j < n and sb + b_weights[j] <= cap_b + 1e-9 and st + t_weights[j] <= cap_t + 1e-9:
            sb += b_weights[j]
            st += t_weights[j]
            j += 1
        segs.append((i, j))
        i = j
    return segs


def _smooth_contiguous_segments(
    segs: list[tuple[int, int]],
    b_weights: list[int],
    t_weights: list[int],
    b_ceil: float,
    t_ceil: float,
    peak_limit: float,
) -> list[tuple[int, int]]:
    k = len(segs)
    if k <= 1:
        return segs

    bounds = [s for s, _ in segs] + [segs[-1][1]]
    seg_b = [sum(b_weights[bounds[p] : bounds[p + 1]]) for p in range(k)]
    seg_t = [sum(t_weights[bounds[p] : bounds[p + 1]]) for p in range(k)]

    def _ratio(b: int, t: int) -> float:
        return max(b / b_ceil, t / t_ceil)

    for _ in range(len(b_weights) * 2):
        moved = False
        for p in range(k - 1):
            cur_r0 = _ratio(seg_b[p], seg_t[p])
            cur_r1 = _ratio(seg_b[p + 1], seg_t[p + 1])
            cur_max = max(cur_r0, cur_r1)
            cur_sq = cur_r0 * cur_r0 + cur_r1 * cur_r1

            if bounds[p + 1] - bounds[p] > 1:
                idx = bounds[p + 1] - 1
                nb0, nt0 = seg_b[p] - b_weights[idx], seg_t[p] - t_weights[idx]
                nb1, nt1 = seg_b[p + 1] + b_weights[idx], seg_t[p + 1] + t_weights[idx]
                nr0, nr1 = _ratio(nb0, nt0), _ratio(nb1, nt1)
                nmax = max(nr0, nr1)
                nsq = nr0 * nr0 + nr1 * nr1
                if nmax <= peak_limit + 1e-9 and (
                    nmax < cur_max - 1e-9 or (abs(nmax - cur_max) <= 1e-9 and nsq < cur_sq - 1e-9)
                ):
                    bounds[p + 1] -= 1
                    seg_b[p], seg_t[p] = nb0, nt0
                    seg_b[p + 1], seg_t[p + 1] = nb1, nt1
                    moved = True
                    continue

            if bounds[p + 2] - bounds[p + 1] > 1:
                idx = bounds[p + 1]
                nb0, nt0 = seg_b[p] + b_weights[idx], seg_t[p] + t_weights[idx]
                nb1, nt1 = seg_b[p + 1] - b_weights[idx], seg_t[p + 1] - t_weights[idx]
                nr0, nr1 = _ratio(nb0, nt0), _ratio(nb1, nt1)
                nmax = max(nr0, nr1)
                nsq = nr0 * nr0 + nr1 * nr1
                if nmax <= peak_limit + 1e-9 and (
                    nmax < cur_max - 1e-9 or (abs(nmax - cur_max) <= 1e-9 and nsq < cur_sq - 1e-9)
                ):
                    bounds[p + 1] += 1
                    seg_b[p], seg_t[p] = nb0, nt0
                    seg_b[p + 1], seg_t[p + 1] = nb1, nt1
                    moved = True
        if not moved:
            break

    return [(bounds[p], bounds[p + 1]) for p in range(k)]


def _solve_contiguous_minimax(
    items: list[TextItem],
    k: int,
    b_ceil: float,
    t_ceil: float,
) -> tuple[float, list[list[TextItem]]]:
    b_weights = [it.pack_bytes for it in items]
    t_weights = [it.pack_tokens for it in items]

    lo = max(max(b / b_ceil, t / t_ceil) for b, t in zip(b_weights, t_weights))
    hi = max(sum(b_weights) / b_ceil, sum(t_weights) / t_ceil)

    best_segs = _greedy_contiguous_segments(b_weights, t_weights, hi * b_ceil, hi * t_ceil)
    assert best_segs is not None

    for _ in range(48):
        mid = 0.5 * (lo + hi)
        segs = _greedy_contiguous_segments(b_weights, t_weights, mid * b_ceil, mid * t_ceil)
        if segs is not None and len(segs) <= k:
            hi = mid
            best_segs = segs
        else:
            lo = mid

    smoothed = _smooth_contiguous_segments(best_segs, b_weights, t_weights, b_ceil, t_ceil, hi)
    peak = max(
        max(
            sum(b_weights[s:e]) / b_ceil,
            sum(t_weights[s:e]) / t_ceil,
        )
        for s, e in smoothed
    )
    groups = [items[s:e] for s, e in smoothed]
    return peak, groups


def _solve_lpt_packs(
    items: list[TextItem],
    k: int,
    b_ceil: float,
    t_ceil: float,
) -> tuple[float, list[list[TextItem]]]:
    order = sorted(
        items,
        key=lambda it: (-max(it.pack_bytes / b_ceil, it.pack_tokens / t_ceil), it.rel_posix),
    )
    bins: list[list[TextItem]] = [[] for _ in range(k)]
    bin_b = [0] * k
    bin_t = [0] * k

    for it in order:
        best_j = min(
            range(k),
            key=lambda j: (
                max((bin_b[j] + it.pack_bytes) / b_ceil, (bin_t[j] + it.pack_tokens) / t_ceil),
                len(bins[j]),
                j,
            ),
        )
        bins[best_j].append(it)
        bin_b[best_j] += it.pack_bytes
        bin_t[best_j] += it.pack_tokens

    non_empty = [sorted(b, key=lambda it: it.rel_posix) for b in bins if b]
    non_empty.sort(key=lambda grp: grp[0].rel_posix)
    peak = max(
        max(
            sum(it.pack_bytes for it in grp) / b_ceil,
            sum(it.pack_tokens for it in grp) / t_ceil,
        )
        for grp in non_empty
    )
    return peak, non_empty


def _lca_posix(paths: list[str]) -> str:
    if not paths:
        return "."
    split_dirs = [p.split("/")[:-1] for p in paths]
    if any(len(d) == 0 for d in split_dirs):
        return "."
    common: list[str] = []
    for col in zip(*split_dirs):
        if len(set(col)) == 1:
            common.append(col[0])
        else:
            break
    return "/".join(common) if common else "."


def _slugify(raw: str) -> str:
    cleaned = raw.replace("/", "__")
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", cleaned).strip("_")
    return (cleaned[:56] or "pocket").lower()


def partition_packs(
    text_items: list[TextItem],
    binary_items: list[BinaryItem],
    max_packs: int,
    max_pack_bytes: int,
    max_pack_tokens: int,
    allow_overflow: bool,
    ext: str,
    extra_fixed_bytes: int = 0,
) -> tuple[list[PackSpec], str]:
    if not text_items:
        return (
            [PackSpec(index=1, slug="binary_ledger", filename=f"01_binary_ledger.{ext}", scope_lca=".", items=[])],
            "ledger",
        )

    binary_overhead = min(len(binary_items), 64) * 140
    fixed_bytes = 2400 + 120 * max_packs + binary_overhead + extra_fixed_bytes
    fixed_tokens = 450 + 30 * max_packs

    eff_b_ceil = float(max(max_pack_bytes - fixed_bytes, 1024))
    eff_t_ceil = float(max(max_pack_tokens - fixed_tokens, max_pack_tokens // 2, 256))

    oversized = [
        it for it in text_items if it.pack_bytes > eff_b_ceil or it.pack_tokens > eff_t_ceil
    ]
    if oversized and not allow_overflow:
        details = ", ".join(
            f"{it.rel_posix} ({it.byte_len} B / ~{it.tokens} tok)" for it in oversized[:5]
        )
        raise SystemExit(
            f"Single file exceeds per-pack ceiling ({max_pack_bytes} B / {max_pack_tokens} tok): {details}. "
            f"Increase --max-pack-bytes / --max-pack-tokens or pass --allow-overflow."
        )

    k_cap = min(max_packs, len(text_items))
    chosen_groups: list[list[TextItem]] | None = None
    strategy = "contiguous"

    for k in range(1, k_cap + 1):
        peak, groups = _solve_contiguous_minimax(text_items, k, eff_b_ceil, eff_t_ceil)
        if peak <= 1.0 + 1e-9:
            chosen_groups = groups
            strategy = "contiguous"
            break

    if chosen_groups is None:
        for k in range(1, k_cap + 1):
            peak, groups = _solve_lpt_packs(text_items, k, eff_b_ceil, eff_t_ceil)
            if peak <= 1.0 + 1e-9:
                chosen_groups = groups
                strategy = "lpt"
                break

    if chosen_groups is None:
        total_b = sum(it.pack_bytes for it in text_items)
        total_t = sum(it.pack_tokens for it in text_items)
        if not allow_overflow:
            raise SystemExit(
                f"Gathered set ({len(text_items)} text files, {total_b} B framed, ~{total_t} tokens) "
                f"cannot fit inside {max_packs} packs at {max_pack_bytes} B / {max_pack_tokens} tok per pack. "
                f"Narrow the gather, raise ceilings, or pass --allow-overflow."
            )
        c_peak, c_groups = _solve_contiguous_minimax(text_items, k_cap, eff_b_ceil, eff_t_ceil)
        l_peak, l_groups = _solve_lpt_packs(text_items, k_cap, eff_b_ceil, eff_t_ceil)
        if l_peak < c_peak * 0.85:
            chosen_groups = l_groups
            strategy = "lpt-overflow"
        else:
            chosen_groups = c_groups
            strategy = "contiguous-overflow"

    used_slugs: dict[str, int] = {}
    specs: list[PackSpec] = []
    for idx, grp in enumerate(chosen_groups, start=1):
        lca = _lca_posix([it.rel_posix for it in grp])
        base_slug = "root" if lca == "." else _slugify(lca)
        cnt = used_slugs.get(base_slug, 0) + 1
        used_slugs[base_slug] = cnt
        slug = base_slug if cnt == 1 else f"{base_slug}_p{cnt}"
        specs.append(
            PackSpec(
                index=idx,
                slug=slug,
                filename=f"{idx:02d}_{slug}.{ext}",
                scope_lca=lca,
                items=grp,
            )
        )
    return specs, strategy


def render_ascii_tree(rel_paths: list[str]) -> str:
    tree: dict[str, dict] = {}
    for p in sorted(rel_paths):
        cur = tree
        parts = p.split("/")
        for seg in parts[:-1]:
            cur = cur.setdefault(seg + "/", {})
        cur.setdefault(parts[-1], {})

    lines: list[str] = ["."]

    def _emit(node: dict[str, dict], prefix: str) -> None:
        items = sorted(node.items(), key=lambda kv: (not kv[0].endswith("/"), kv[0]))
        total = len(items)
        for i, (name, child) in enumerate(items):
            last = i == total - 1
            conn = "└── " if last else "├── "
            lines.append(f"{prefix}{conn}{name}")
            if child:
                _emit(child, prefix + ("    " if last else "│   "))

    _emit(tree, "")
    return "\n".join(lines)


def render_packs(
    project_name: str,
    specs: list[PackSpec],
    binary_items: list[BinaryItem],
    strategy: str,
) -> dict[str, str]:
    k_total = len(specs)
    atlas_rows = [
        "| Pack | Scope | Files | Bytes | Est. Tokens |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for sp in specs:
        b_sum = sum(it.byte_len for it in sp.items)
        t_sum = sum(it.tokens for it in sp.items)
        atlas_rows.append(
            f"| {sp.filename} | {sp.scope_lca} | {len(sp.items)} | {b_sum} | {t_sum} |"
        )
    atlas_md = "\n".join(atlas_rows)

    rendered: dict[str, str] = {}
    for sp in specs:
        p_bytes = sum(it.byte_len for it in sp.items)
        p_tokens = sum(it.tokens for it in sp.items)
        digest = hashlib.sha256(
            "\n".join(f"{it.rel_posix}:{it.utf8_sha256}" for it in sp.items).encode("utf-8")
        ).hexdigest()

        parts: list[str] = [
            f"# Pocket Context Pack [{sp.index}/{k_total}]: {sp.slug}",
            "",
            f"- **Project**: {project_name}",
            f"- **Scope**: {sp.scope_lca}",
            f"- **Partition**: {strategy} (verbatim, zero AST stripping)",
            f"- **Files**: {len(sp.items)}",
            f"- **Source Payload**: {p_bytes} bytes | ~{p_tokens} BPE tokens",
            f"- **Pack Digest**: {digest}",
            "",
            "## Global Pack Atlas",
            "",
            atlas_md,
        ]

        if sp.index == 1 and binary_items:
            parts.extend([
                "",
                "## Binary Assets (Non-Text Ledger)",
                "",
                "| Path | Bytes | Magic (8B) | SHA-256 |",
                "| :--- | ---: | :--- | :--- |",
            ])
            for bn in binary_items[:64]:
                parts.append(f"| {bn.rel_posix} | {bn.byte_len} | {bn.magic_hex} | {bn.sha256} |")
            if len(binary_items) > 64:
                parts.append(f"| ... ({len(binary_items) - 64} additional binary entries omitted) | - | - | - |")

        tree_str = render_ascii_tree([it.rel_posix for it in sp.items])
        tree_fence = "`" * max(3, longest_backtick_run(tree_str) + 1)
        parts.extend([
            "",
            "## Pack Topology & File Manifest",
            "",
            f"{tree_fence}text",
            tree_str,
            tree_fence,
            "",
            "| Order | Path | Bytes | Lines | Est. Tokens | SHA-256 |",
            "| ---: | :--- | ---: | ---: | ---: | :--- |",
        ])
        for seq, it in enumerate(sp.items, start=1):
            parts.append(
                f"| {sp.index}.{seq} | {it.rel_posix} | {it.byte_len} | {it.line_count} | {it.tokens} | {it.utf8_sha256} |"
            )

        parts.extend(["", "## Source Payload", ""])
        for seq, it in enumerate(sp.items, start=1):
            fence = "`" * it.fence_len
            eof_flag = "yes" if it.has_eof_nl else "no"
            parts.append(f"### [{sp.index}.{seq}] {it.rel_posix}")
            parts.append(
                f"- **SHA-256**: {it.utf8_sha256} | **Disk-SHA-256**: {it.disk_sha256}"
                f" | **Encoding**: {it.encoding_note} | **Bytes**: {it.byte_len}"
                f" | **Lines**: {it.line_count} | **Fence**: {it.fence_len} | **EOF-NL**: {eof_flag}"
            )
            parts.append("")
            body = it.text if it.has_eof_nl else (it.text + "\n")
            parts.append(f"{fence}{it.lang}\n{body}{fence}")
            parts.append("")

        rendered[sp.filename] = "\n".join(parts)

    return rendered


def build_verified_packs(
    project_name: str,
    text_items: list[TextItem],
    binary_items: list[BinaryItem],
    max_packs: int,
    max_pack_bytes: int,
    max_pack_tokens: int,
    allow_overflow: bool,
    ext: str,
) -> tuple[list[PackSpec], dict[str, str], str]:
    extra_fixed = 0
    for _ in range(5):
        specs, strategy = partition_packs(
            text_items=text_items,
            binary_items=binary_items,
            max_packs=max_packs,
            max_pack_bytes=max_pack_bytes,
            max_pack_tokens=max_pack_tokens,
            allow_overflow=allow_overflow,
            ext=ext,
            extra_fixed_bytes=extra_fixed,
        )
        rendered = render_packs(project_name, specs, binary_items, strategy)
        if allow_overflow or not text_items:
            verify_packs_in_ram(rendered, text_items)
            return specs, rendered, strategy
        max_over = max(len(content.encode("utf-8")) - max_pack_bytes for content in rendered.values())
        if max_over <= 0:
            verify_packs_in_ram(rendered, text_items)
            return specs, rendered, strategy
        extra_fixed += max_over + 512

    raise SystemExit(
        f"Rendered pack framing exceeded --max-pack-bytes ({max_pack_bytes} B). "
        f"Increase --max-pack-bytes or pass --allow-overflow."
    )


def verify_packs_in_ram(rendered: dict[str, str], text_items: list[TextItem]) -> None:
    expected = {it.rel_posix: it for it in text_items}
    seen: set[str] = set()

    for pname, content in rendered.items():
        pos = content.find("\n## Source Payload\n")
        if pos == -1 and expected:
            raise RuntimeError(f"Pack {pname} missing Source Payload section.")
        scan = content[pos:] if pos != -1 else ""

        for m in PAYLOAD_HDR_RE.finditer(scan):
            rel = m.group(2)
            rec_sha = m.group(3)
            fence_len = int(m.group(8))
            eof_nl = m.group(9) == "yes"

            if rel in seen:
                raise RuntimeError(f"Duplicate file serialization: {rel}")
            if rel not in expected:
                raise RuntimeError(f"Unexpected file serialized in {pname}: {rel}")
            seen.add(rel)

            orig = expected[rel]
            fence = "`" * fence_len
            open_prefix = f"{fence}{orig.lang}\n"
            start = m.end()
            if not scan.startswith(open_prefix, start):
                raise RuntimeError(f"Malformed opening fence for {rel} in {pname}")
            body_start = start + len(open_prefix)
            close_marker = f"\n{fence}\n"
            if scan.startswith(f"{fence}\n", body_start):
                extracted = ""
            else:
                close_pos = scan.find(close_marker, body_start)
                if close_pos == -1:
                    if scan.endswith(f"\n{fence}"):
                        close_pos = len(scan) - len(fence) - 1
                    else:
                        raise RuntimeError(f"Missing closing fence for {rel} in {pname}")
                extracted = scan[body_start : close_pos + 1]
            if not eof_nl:
                if not extracted.endswith("\n"):
                    raise RuntimeError(f"EOF newline framing mismatch on {rel}")
                extracted = extracted[:-1]
            digest = hashlib.sha256(extracted.encode("utf-8")).hexdigest()
            if digest != orig.utf8_sha256 or digest != rec_sha:
                raise RuntimeError(
                    f"SHA-256 round-trip mismatch for {rel}: got {digest}, expected {orig.utf8_sha256}"
                )

    if seen != set(expected.keys()):
        missing = sorted(set(expected.keys()) - seen)
        raise RuntimeError(f"Mass conservation failure; missing files: {missing[:8]}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name or "gather_pockets.py",
        description="Incremental mirrored file gatherer and lossless <=10-file LLM context packer.",
    )
    p.add_argument("--root", default=".", help="Repository root to scan (default: current directory).")
    p.add_argument("--out", default=None, help=f"Mirrored pocket directory (default: <root>/{DEFAULT_OUT_DIR}).")
    p.add_argument("--clean", action="store_true", help="Remove mirrored pocket directory before running.")
    p.add_argument("--status", action="store_true", help="Show pocket contents, staleness vs --root, and token totals.")
    p.add_argument("--sync", action="store_true", help="Refresh existing pocket files from --root before status/packing.")
    p.add_argument("--prune", action="store_true", help="With --sync, remove pocket files deleted from --root.")
    p.add_argument(
        "--drop",
        action="append",
        nargs="+",
        default=[],
        metavar="SPEC",
        help="Remove matching file(s) from the pocket directory and manifest (repeatable).",
    )
    p.add_argument("--dry-run", action="store_true", help="Preview operations and pack plan without writing to disk.")
    p.add_argument("--strict", action="store_true", help="Exit non-zero if any explicit --file or --drop target is missing or ambiguous.")
    p.add_argument("--no-gitignore", action="store_true", help="Do not apply .gitignore/.ignore rules during repository scan.")

    p.add_argument(
        "-f", "--file",
        dest="files",
        action="append",
        nargs="+",
        default=[],
        metavar="SPEC",
        help="File paths, suffixes, basenames, globs, or @filelist.txt to gather (repeatable).",
    )
    p.add_argument(
        "-s", "--string",
        dest="strings",
        action="append",
        nargs="+",
        default=[],
        metavar="TEXT",
        help="Case-sensitive string(s) to match across repository files (repeatable).",
    )
    p.add_argument("--match-all", action="store_true", help="Require every --string pattern to match in a file (AND instead of OR).")
    p.add_argument("--whole-word", action="store_true", help="Match --string literals on identifier boundaries.")
    p.add_argument("--regex", action="store_true", help="Interpret --string patterns as case-sensitive regular expressions.")
    p.add_argument("--ext", action="append", nargs="+", default=[], help="Restrict --string and glob searches to these extensions (e.g. .rs .toml).")
    p.add_argument("--exclude", action="append", nargs="+", default=[], help="Additional gitignore-style exclusion patterns.")
    p.add_argument("--max-bytes", type=int, default=16 * 1024 * 1024, help="Maximum file size for --string scans in bytes (default: 16 MiB).")

    p.add_argument("--pack", action="store_true", help="Concatenate all mirrored pocket files verbatim into <= --max-packs context bundles.")
    p.add_argument("--pack-out", default=None, help=f"Packed context output directory (default: <root>/{DEFAULT_PACK_DIR}).")
    p.add_argument("--pack-clean", action="store_true", help="Remove packed context directory before running.")
    p.add_argument("--max-packs", type=int, default=10, help="Hard maximum number of output context packs (default: 10).")
    p.add_argument("--max-pack-bytes", type=int, default=512 * 1024, help="Hard byte ceiling per rendered pack (default: 524288).")
    p.add_argument("--max-pack-tokens", type=int, default=150_000, help="Estimated BPE token ceiling per pack (default: 150000).")
    p.add_argument("--pack-ext", choices=("md", "txt"), default="md", help="Packed context file extension (default: md).")
    p.add_argument("--allow-overflow", action="store_true", help="Relax per-pack byte/token ceilings while still enforcing <= --max-packs.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.max_packs < 1:
        raise SystemExit("--max-packs must be >= 1.")
    if args.max_pack_bytes < 4096:
        raise SystemExit("--max-pack-bytes must be >= 4096.")
    if args.max_pack_tokens < 512:
        raise SystemExit("--max-pack-tokens must be >= 512.")
    if args.max_bytes < 1:
        raise SystemExit("--max-bytes must be >= 1.")

    flat_files = [item for group in args.files for item in group]
    flat_strings = [item for group in args.strings for item in group]
    flat_drops = [item for group in args.drop for item in group]
    flat_exts = [item for group in args.ext for item in group]
    flat_excludes = [item for group in args.exclude for item in group]

    if args.clean and flat_drops:
        raise SystemExit("Contradictory flags: --clean removes the entire pocket, making --drop redundant.")
    if args.clean and args.sync:
        raise SystemExit("Contradictory flags: --clean removes the pocket before --sync can refresh it.")
    if args.prune and not args.sync:
        raise SystemExit("--prune requires --sync.")
    if args.whole_word and args.regex:
        raise SystemExit("Contradictory flags: --whole-word cannot be combined with --regex.")
    if (args.match_all or args.whole_word or args.regex) and not flat_strings:
        raise SystemExit("--match-all, --whole-word, and --regex require -s/--string.")

    has_gather = bool(flat_files or flat_strings)
    has_action = bool(
        has_gather
        or flat_drops
        or args.sync
        or args.status
        or args.pack
        or args.clean
        or args.pack_clean
    )
    if not has_action:
        raise SystemExit(
            "Nothing to do: pass -f/--file, -s/--string, --drop, --sync, --status, --pack, --clean, or --pack-clean."
        )

    root = Path(args.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"Root directory does not exist: {root}")

    out_dir = Path(args.out).resolve() if args.out else (root / DEFAULT_OUT_DIR)
    pack_dir = Path(args.pack_out).resolve() if args.pack_out else (root / DEFAULT_PACK_DIR)
    self_path = Path(__file__).resolve()

    validate_output_paths(root, out_dir, pack_dir, do_pack=args.pack)

    prefix = "[dry-run] " if args.dry_run else ""

    if args.clean:
        if args.dry_run:
            print(f"[dry-run] Would remove: {out_dir}")
        else:
            removed = safe_remove_dir(out_dir, root)
            print(f"{'Removed' if removed else 'Already clean'}: {out_dir}")

    if args.pack_clean:
        if args.dry_run:
            print(f"[dry-run] Would remove: {pack_dir}")
        else:
            removed = safe_remove_dir(pack_dir, root)
            print(f"{'Removed' if removed else 'Already clean'}: {pack_dir}")

    strict_errors = 0
    dropped_set: set[str] = set()

    if flat_drops:
        dropped, missing, ambiguous = drop_from_pocket(root, out_dir, flat_drops, dry_run=args.dry_run)
        dropped_set.update(dropped)
        for item in missing:
            strict_errors += 1
            print(f"MISSING --drop target: {item}", file=sys.stderr)
        for item, cands in ambiguous:
            strict_errors += 1
            preview = ", ".join(cands[:8]) + (" ..." if len(cands) > 8 else "")
            print(f"AMBIGUOUS --drop target {item!r} ({len(cands)} matches): {preview}", file=sys.stderr)
        print(f"{prefix}Pocket drop -> {out_dir}: {len(dropped)} removed")
        for rel in dropped:
            print(f"  - {rel}")

    synced_map: dict[str, Path] | None = None
    if args.sync:
        effective, updated, unchanged, missing_in_root = sync_pocket(
            root=root,
            out_dir=out_dir,
            prune_missing=args.prune,
            dry_run=args.dry_run,
        )
        for rel in dropped_set:
            effective.pop(rel, None)
        synced_map = effective
        pruned_note = f", {len(missing_in_root)} pruned" if args.prune else f", {len(missing_in_root)} missing-in-root"
        print(f"{prefix}Pocket sync -> {out_dir}: {updated} updated, {unchanged} unchanged{pruned_note}")
        for rel in missing_in_root:
            action = "pruned" if args.prune else "kept snapshot"
            print(f"  ! {rel} (deleted from root; {action})", file=sys.stderr)

    ext_filter = {
        (e if e.startswith(".") else f".{e}").lower()
        for e in flat_exts
        if e.strip()
    }

    gathered: dict[str, tuple[Path, list[str]]] = {}
    if has_gather:
        repo_files = discover_repo_files(
            root=root,
            out_dir=out_dir,
            pack_dir=pack_dir,
            self_path=self_path,
            extra_excludes=flat_excludes,
            respect_gitignore=not args.no_gitignore,
        )

        if flat_files:
            expanded = expand_file_specs(flat_files, root)
            f_matched, missing, ambiguous = resolve_specs_against(
                specs=expanded,
                candidates=repo_files,
                direct_root=root,
                ext_filter=ext_filter,
                reason_prefix="file",
            )
            for rel, (fpath, reasons) in f_matched.items():
                gathered[rel] = (fpath, list(reasons))
            for item in missing:
                strict_errors += 1
                print(f"MISSING --file target: {item}", file=sys.stderr)
            for item, cands in ambiguous:
                strict_errors += 1
                preview = ", ".join(cands[:8]) + (" ..." if len(cands) > 8 else "")
                print(f"AMBIGUOUS --file target {item!r} ({len(cands)} matches): {preview}", file=sys.stderr)

        if flat_strings:
            s_matched, hit_counts, scanned_text = match_string_specs(
                patterns=flat_strings,
                repo_files=repo_files,
                ext_filter=ext_filter,
                max_bytes=args.max_bytes,
                match_all=args.match_all,
                whole_word=args.whole_word,
                use_regex=args.regex,
            )
            for rel, (fpath, reasons) in s_matched.items():
                if rel in gathered:
                    existing_reasons = gathered[rel][1]
                    for r in reasons:
                        if r not in existing_reasons:
                            existing_reasons.append(r)
                else:
                    gathered[rel] = (fpath, list(reasons))

            mode_label = "AND" if args.match_all else "OR"
            print(f"String scan ({mode_label}): {scanned_text} text files scanned")
            for pat in flat_strings:
                print(f"  {pat!r}: {hit_counts[pat]} file(s)")

        if strict_errors and args.strict:
            return 2

        copied, unchanged = materialize_pocket(root, out_dir, gathered, dry_run=args.dry_run)
        print(
            f"{prefix}Pocket gather -> {out_dir}: "
            f"{len(gathered)} matched ({copied} copied, {unchanged} unchanged)"
        )
        for rel in sorted(gathered.keys()):
            print(f"  {rel}")
    elif strict_errors and args.strict:
        return 2

    if args.status:
        print_pocket_status(root, out_dir)

    if args.pack:
        if args.dry_run:
            if args.clean:
                pocket_map: dict[str, Path] = {}
            elif synced_map is not None:
                pocket_map = dict(synced_map)
            else:
                pocket_map = collect_pocket_files(out_dir)
                for rel in dropped_set:
                    pocket_map.pop(rel, None)
            for rel, (fpath, _) in gathered.items():
                pocket_map[rel] = fpath
        else:
            pocket_map = collect_pocket_files(out_dir)

        if not pocket_map:
            raise SystemExit(f"No files available in {out_dir} to pack.")

        text_items, binary_items = load_items_from_paths(pocket_map)
        specs, rendered, strategy = build_verified_packs(
            project_name=root.name,
            text_items=text_items,
            binary_items=binary_items,
            max_packs=args.max_packs,
            max_pack_bytes=args.max_pack_bytes,
            max_pack_tokens=args.max_pack_tokens,
            allow_overflow=args.allow_overflow,
            ext=args.pack_ext,
        )

        if not args.dry_run:
            safe_remove_dir(pack_dir, root)
            pack_dir.mkdir(parents=True, exist_ok=True)
            for fname, content in sorted(rendered.items()):
                (pack_dir / fname).write_bytes(content.encode("utf-8"))

        tot_b = sum(len(content.encode("utf-8")) for content in rendered.values())
        tot_t = sum(it.tokens for it in text_items)
        print(
            f"{prefix}Context pack ({strategy}) -> {pack_dir}: "
            f"{len(specs)}/{args.max_packs} pack(s), {len(text_items)} text file(s), "
            f"{len(binary_items)} binary ledger entry(s), {tot_b} packed bytes (~{tot_t} tokens) | VERIFY: PASS"
        )
        for sp in specs:
            raw_b = len(rendered[sp.filename].encode("utf-8"))
            tok = sum(it.tokens for it in sp.items)
            print(f"  {sp.filename:<40} files={len(sp.items):<4} bytes={raw_b:<8} tokens=~{tok}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())