#!/usr/bin/env python3
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import concurrent.futures
import datetime as _dt
import difflib
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


DEFAULT_OUT_DIR = "VersionDiff"
DEFAULT_PACK_DIR = "VersionDiff_Pack"
OVERVIEW_NAME = "00_OVERVIEW.md"
MANIFEST_NAME = "manifest.json"
ALL_DIFF_NAME = "all_changes.diff"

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
    "PocketFiles",
    "PocketFiles_Pack",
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

ALL_STATUS_CODES: tuple[str, ...] = ("M", "A", "D", "R", "B", "EOL", "WS")

TOKEN_SPLIT_RE = re.compile(
    r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+(?:\.\d+)?|[^\w\s]|\s+"
)
BACKTICK_RUN_RE = re.compile(r"`+")
HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
WS_COLLAPSE_RE = re.compile(r"[ \t]+")
PAYLOAD_HDR_RE = re.compile(
    r"^### \[(\d+\.\d+)\] (.+)\n- \*\*SHA-256\*\*: ([0-9a-f]{64}) \| \*\*Disk-SHA-256\*\*: ([0-9a-f]{64})"
    r" \| \*\*Encoding\*\*: ([^|]+) \| \*\*Bytes\*\*: (\d+) \| \*\*Lines\*\*: (\d+)"
    r" \| \*\*Fence\*\*: (\d+) \| \*\*EOF-NL\*\*: (yes|no)(?: \| \*\*Meta\*\*: ([^\n]+))?\n\n",
    re.M,
)

SYMBOL_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "rust": [
        re.compile(
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+)?"
            r"(?:extern\s+\"[^\"]+\"\s+)?(fn|struct|enum|trait|mod|union|type|const|static|macro_rules!)\s+([A-Za-z_][A-Za-z0-9_]*)"
        ),
        re.compile(r"^\s*(?:unsafe\s+)?(impl)(?:<[^>]*>)?\s+([^{;]+)"),
    ],
    "python": [
        re.compile(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ],
    "c_like": [
        re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(class|struct|namespace|enum|union)\s+([A-Za-z_][A-Za-z0-9_:]*)"),
        re.compile(
            r"^(?!\s*(?:if|for|while|switch|catch|return|else|case|default)\b)"
            r"\s*(?:[A-Za-z_][A-Za-z0-9_:<>*&\s]+?\s+)?([A-Za-z_~][A-Za-z0-9_:~]*)\s*\([^;]*\)\s*(?:const\s*)?(?:\{|$)"
        ),
    ],
    "js_ts": [
        re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)"),
        re.compile(r"^\s*(?:export\s+)?(const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"),
    ],
    "go": [
        re.compile(r"^\s*(func)\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)"),
        re.compile(r"^\s*(type)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ],
    "powershell": [
        re.compile(r"^\s*(function|filter|class)\s+([A-Za-z_][A-Za-z0-9_-]*)", re.I),
    ],
    "shell": [
        re.compile(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)"),
    ],
    "toml": [
        re.compile(r"^\s*(\[\[?[^\]\n]+\]\]?)"),
    ],
    "yaml": [
        re.compile(r"^([A-Za-z_][A-Za-z0-9_.-]*)\s*:"),
    ],
    "markdown": [
        re.compile(r"^\s*(#{1,4}\s+.+)"),
    ],
}

LANG_SYMBOL_GROUP: dict[str, str] = {
    "rust": "rust",
    "python": "python",
    "c": "c_like", "cpp": "c_like", "cuda": "c_like", "hlsl": "c_like", "glsl": "c_like", "wgsl": "c_like",
    "java": "c_like", "kotlin": "c_like",
    "javascript": "js_ts", "jsx": "js_ts", "typescript": "js_ts", "tsx": "js_ts",
    "go": "go",
    "powershell": "powershell",
    "bash": "shell", "zsh": "shell",
    "toml": "toml", "ini": "toml",
    "yaml": "yaml",
    "markdown": "markdown",
}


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
    def __init__(self, root: Path, extra_patterns: Iterable[str], load_gitignores: bool = True) -> None:
        self.root = root
        self.rules: list[IgnoreRule] = []
        if load_gitignores:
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


def normalize_rel(raw: str) -> str:
    s = raw.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.strip("/")


def _slugify(raw: str, max_len: int = 56) -> str:
    cleaned = raw.replace("/", "__")
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", cleaned).strip("_.-")
    return (cleaned[:max_len] or "diff").lower()


def build_dir_suffix(custom_name: str | None, timestamp: bool) -> str:
    parts: list[str] = []
    if custom_name:
        parts.append(_slugify(custom_name, max_len=48))
    if timestamp:
        parts.append(_dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    return ("_" + "_".join(parts)) if parts else ""


def describe_comparison(old_root: Path, new_root: Path) -> tuple[str, str]:
    o_name = old_root.name or str(old_root)
    n_name = new_root.name or str(new_root)
    if o_name.lower() == n_name.lower():
        o_parts = [p for p in old_root.parts if p not in ("/", "\\") and not p.endswith(":\\") and not p.endswith(":")]
        n_parts = [p for p in new_root.parts if p not in ("/", "\\") and not p.endswith(":\\") and not p.endswith(":")]
        o_parent = o_parts[-2] if len(o_parts) >= 2 else (old_root.drive.rstrip(":") or "old")
        n_parent = n_parts[-2] if len(n_parts) >= 2 else (new_root.drive.rstrip(":") or "new")
        o_label = f"{o_parent}/{o_name}"
        n_label = f"{n_parent}/{n_name}"
        return o_label, n_label
    return o_name, n_name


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


def decode_text_strict(raw: bytes, suffix: str = "") -> tuple[str, str] | None:
    if suffix.lower() in BINARY_EXTENSIONS:
        return None
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig"), "utf-8-bom"
        except UnicodeDecodeError:
            return None
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16"), "utf-16->utf-8"
        except UnicodeDecodeError:
            return None
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        if raw:
            sample = raw[:65536]
            ctrl = sum(1 for b in sample if b < 32 and b not in (9, 10, 12, 13))
            if (ctrl / len(sample)) > 0.02:
                return None
        return raw.decode("latin-1"), "latin-1->utf-8"


def safe_remove_dir(target: Path, protected_roots: Iterable[Path]) -> bool:
    if target.is_symlink():
        raise RuntimeError(f"Refusing to remove symlinked directory: {target}")
    if not target.exists():
        return False
    if not target.is_dir():
        raise RuntimeError(f"Target exists and is not a directory: {target}")
    res_target = target.resolve()
    if res_target == Path(res_target.anchor):
        raise RuntimeError(f"Refusing unsafe removal of root directory: {res_target}")
    for root in protected_roots:
        res_root = root.resolve()
        if res_target == res_root or res_root.is_relative_to(res_target):
            raise RuntimeError(f"Refusing unsafe removal of {res_target} (protects {res_root})")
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


def validate_output_paths(
    protected_roots: list[Path],
    out_dir: Path,
    pack_dir: Path,
    do_pack: bool,
) -> None:
    for label, cand in (("--out", out_dir), ("--pack-out", pack_dir)):
        if cand == Path(cand.anchor):
            raise SystemExit(f"Unsafe {label} path (drive/filesystem root): {cand}")
        for root in protected_roots:
            res_root = root.resolve()
            if cand == res_root or res_root.is_relative_to(cand):
                raise SystemExit(f"Unsafe {label} path ({cand}) overlaps protected root ({res_root}).")
    if do_pack and (
        pack_dir == out_dir
        or pack_dir.is_relative_to(out_dir)
        or out_dir.is_relative_to(pack_dir)
    ):
        raise SystemExit(f"--pack-out ({pack_dir}) and --out ({out_dir}) must not overlap.")


def expand_file_specs(raw_specs: list[str], search_roots: list[Path]) -> list[str]:
    out: list[str] = []
    for item in raw_specs:
        if item.startswith("@") and len(item) > 1:
            spec_p = Path(item[1:])
            resolved: Path | None = None
            if spec_p.is_file():
                resolved = spec_p
            else:
                for base in search_roots:
                    cand = base / spec_p
                    if cand.is_file():
                        resolved = cand
                        break
            if resolved is None:
                raise SystemExit(f"File list not found: {item[1:]}")
            for line in resolved.read_text(encoding="utf-8", errors="replace").splitlines():
                cleaned = line.strip()
                if cleaned and not cleaned.startswith("#"):
                    out.append(cleaned)
        else:
            out.append(item)
    return out


def discover_tree_files(
    root: Path,
    excluded_abs_dirs: set[Path],
    self_path: Path,
    extra_excludes: list[str],
    extra_exclude_dirs: set[str],
    respect_gitignore: bool,
    use_default_excludes: bool,
) -> dict[str, Path]:
    automaton = (
        IgnoreAutomaton(root, extra_excludes, load_gitignores=respect_gitignore)
        if (respect_gitignore or extra_excludes)
        else None
    )
    ignore_dir_names = (set(DEFAULT_IGNORE_DIRS) if use_default_excludes else set()) | extra_exclude_dirs
    try:
        st = self_path.stat()
        self_id: tuple[int, int] | None = (st.st_dev, st.st_ino)
    except OSError:
        self_id = None
    res_self = self_path.resolve()

    found: dict[str, Path] = {}
    for cur_root, dirs, filenames in os.walk(root, topdown=True, followlinks=False):
        cur_path = Path(cur_root)
        if automaton is not None and respect_gitignore:
            automaton.load_dir(cur_path)
        rel_cur = "." if cur_path == root else cur_path.relative_to(root).as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirs):
            dpath = cur_path / dname
            if dpath.is_symlink():
                continue
            if dname in ignore_dir_names:
                continue
            try:
                res_d = dpath.resolve()
            except OSError:
                continue
            if res_d in excluded_abs_dirs or not res_d.is_relative_to(root):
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
            found[rel_posix] = fpath

    return found


def filter_rel_paths(
    all_rels: list[str],
    file_specs: list[str],
    ext_filter: set[str],
) -> tuple[set[str], list[str]]:
    if not file_specs and not ext_filter:
        return set(all_rels), []

    candidates = all_rels
    if ext_filter:
        candidates = [r for r in candidates if Path(r).suffix.lower() in ext_filter]

    if not file_specs:
        return set(candidates), []

    exact_set = set(candidates)
    lower_map: dict[str, list[str]] = {}
    for rel in candidates:
        lower_map.setdefault(rel.lower(), []).append(rel)

    selected: set[str] = set()
    unmatched: list[str] = []

    for raw in file_specs:
        norm = normalize_rel(raw)
        if not norm:
            continue
        is_glob = any(ch in norm for ch in "*?[")
        if is_glob:
            hits = [r for r in candidates if fnmatch.fnmatchcase(r, norm)]
            if not hits and os.name == "nt":
                low_norm = norm.lower()
                hits = [r for r in candidates if fnmatch.fnmatchcase(r.lower(), low_norm)]
            if hits:
                selected.update(hits)
            else:
                unmatched.append(raw)
            continue

        if norm in exact_set:
            selected.add(norm)
            continue

        dir_prefix = norm + "/"
        dir_hits = [r for r in candidates if r.startswith(dir_prefix)]
        if not dir_hits and os.name == "nt":
            low_pref = dir_prefix.lower()
            dir_hits = [r for r in candidates if r.lower().startswith(low_pref)]
        if dir_hits:
            selected.update(dir_hits)
            continue

        if os.name == "nt" and norm.lower() in lower_map:
            selected.update(lower_map[norm.lower()])
            continue

        suffix = "/" + norm
        suffix_hits = [r for r in candidates if r.endswith(suffix)]
        if suffix_hits:
            selected.update(suffix_hits)
            continue

        if "/" not in norm:
            base_hits = [r for r in candidates if r.rsplit("/", 1)[-1] == norm]
            if not base_hits and os.name == "nt":
                low_n = norm.lower()
                base_hits = [r for r in candidates if r.rsplit("/", 1)[-1].lower() == low_n]
            if base_hits:
                selected.update(base_hits)
                continue

        unmatched.append(raw)

    return selected, unmatched

def extract_symbol_from_line(line: str, group: str) -> str | None:
    patterns = SYMBOL_PATTERNS.get(group)
    if not patterns:
        return None
    stripped = line.strip()
    if not stripped or stripped.startswith(("//", "#", "--", "/*", "*", "<!--")):
        if group != "markdown" or not stripped.startswith("#"):
            return None
    for pat in patterns:
        m = pat.match(line)
        if m:
            if m.lastindex and m.lastindex >= 2:
                head = f"{m.group(1)} {m.group(2).strip()}"
            else:
                head = m.group(1).strip()
            head = re.sub(r"\s+", " ", head)
            return head[:90]
    return None


def build_symbol_index(lines: list[str], lang: str) -> list[str]:
    group = LANG_SYMBOL_GROUP.get(lang)
    if not group or not lines:
        return []
    out: list[str] = []
    current = ""
    for line in lines:
        sym = extract_symbol_from_line(line, group)
        if sym is not None:
            current = sym
        out.append(current)
    return out


def _normalize_ws_lines(text: str) -> list[str]:
    return [
        WS_COLLAPSE_RE.sub(" ", ln.strip())
        for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]


def _split_lines_lf(text: str) -> list[str]:
    return text.replace("\r\n", "\n").replace("\r", "\n").splitlines()


def _detect_eol_style(text: str) -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    if crlf and not lf and not cr:
        return "CRLF"
    if lf and not crlf and not cr:
        return "LF"
    if cr and not crlf and not lf:
        return "CR"
    if crlf or lf or cr:
        return "MIXED"
    return "NONE"


@dataclass
class DiffRecord:
    rel_posix: str
    status: str
    old_rel: str | None = None
    new_rel: str | None = None
    similarity: int | None = None
    is_binary: bool = False
    old_bytes: int = 0
    new_bytes: int = 0
    old_sha256: str = ""
    new_sha256: str = ""
    old_magic: str = ""
    new_magic: str = ""
    old_lines: int = 0
    new_lines: int = 0
    old_eol: str = ""
    new_eol: str = ""
    lang: str = "text"
    added_lines: int = 0
    deleted_lines: int = 0
    hunk_count: int = 0
    touched_symbols: list[str] = field(default_factory=list)
    diff_text: str = ""
    diff_file_rel: str | None = None
    diff_skipped_reason: str | None = None
    est_diff_tokens: int = 0


def _hash_entry(rel: str, path: Path) -> tuple[str, int, str]:
    size, digest = sha256_file(path)
    return rel, size, digest


def hash_paths_parallel(rel_to_path: dict[str, Path], workers: int) -> dict[str, tuple[int, str]]:
    if not rel_to_path:
        return {}
    results: dict[str, tuple[int, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_hash_entry, rel, p) for rel, p in rel_to_path.items()]
        for fut in concurrent.futures.as_completed(futs):
            rel, size, digest = fut.result()
            results[rel] = (size, digest)
    return results


def _path_affinity(a: str, b: str) -> tuple[int, int]:
    a_base = a.rsplit("/", 1)[-1]
    b_base = b.rsplit("/", 1)[-1]
    same_base = 1 if a_base == b_base else 0
    a_parts = a.split("/")[:-1]
    b_parts = b.split("/")[:-1]
    shared_dirs = 0
    for pa, pb in zip(a_parts, b_parts):
        if pa == pb:
            shared_dirs += 1
        else:
            break
    return (same_base, shared_dirs)


def detect_renames(
    only_old: dict[str, tuple[Path, int, str]],
    only_new: dict[str, tuple[Path, int, str]],
    enable_fuzzy: bool,
    threshold: float,
    rename_limit: int,
    max_diff_bytes: int,
) -> tuple[list[tuple[str, str, int]], set[str], set[str]]:
    renames: list[tuple[str, str, int]] = []
    matched_old: set[str] = set()
    matched_new: set[str] = set()

    old_by_sha: dict[str, list[str]] = {}
    new_by_sha: dict[str, list[str]] = {}
    for rel, (_, sz, sha) in only_old.items():
        if sz > 0:
            old_by_sha.setdefault(sha, []).append(rel)
    for rel, (_, sz, sha) in only_new.items():
        if sz > 0:
            new_by_sha.setdefault(sha, []).append(rel)

    for sha in sorted(set(old_by_sha) & set(new_by_sha)):
        o_list = sorted(old_by_sha[sha])
        n_list = sorted(new_by_sha[sha])
        pairs: list[tuple[tuple[int, int], str, str]] = []
        for o_rel in o_list:
            for n_rel in n_list:
                pairs.append((_path_affinity(o_rel, n_rel), o_rel, n_rel))
        pairs.sort(key=lambda x: (-x[0][0], -x[0][1], x[1], x[2]))
        for _, o_rel, n_rel in pairs:
            if o_rel in matched_old or n_rel in matched_new:
                continue
            renames.append((o_rel, n_rel, 100))
            matched_old.add(o_rel)
            matched_new.add(n_rel)

    if not enable_fuzzy:
        return renames, matched_old, matched_new

    rem_old = sorted(r for r in only_old if r not in matched_old)
    rem_new = sorted(r for r in only_new if r not in matched_new)
    if not rem_old or not rem_new:
        return renames, matched_old, matched_new
    if len(rem_old) > rename_limit or len(rem_new) > rename_limit:
        return renames, matched_old, matched_new

    old_texts: dict[str, tuple[int, str, str]] = {}
    for rel in rem_old:
        p, sz, _ = only_old[rel]
        if sz == 0 or sz > max_diff_bytes or p.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        dec = decode_text_strict(raw, p.suffix)
        if dec is not None:
            old_texts[rel] = (sz, p.suffix.lower(), dec[0])

    new_texts: dict[str, tuple[int, str, str]] = {}
    for rel in rem_new:
        p, sz, _ = only_new[rel]
        if sz == 0 or sz > max_diff_bytes or p.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        dec = decode_text_strict(raw, p.suffix)
        if dec is not None:
            new_texts[rel] = (sz, p.suffix.lower(), dec[0])

    min_size_ratio = max(0.35, threshold * 0.65)
    scored: list[tuple[float, tuple[int, int], str, str]] = []
    for o_rel, (o_sz, o_ext, o_txt) in old_texts.items():
        o_base = o_rel.rsplit("/", 1)[-1]
        for n_rel, (n_sz, n_ext, n_txt) in new_texts.items():
            ratio_sz = min(o_sz, n_sz) / max(o_sz, n_sz)
            if ratio_sz < min_size_ratio:
                continue
            n_base = n_rel.rsplit("/", 1)[-1]
            if o_ext != n_ext and o_base != n_base:
                continue
            sm = difflib.SequenceMatcher(None, o_txt, n_txt, autojunk=False)
            if sm.quick_ratio() < threshold:
                continue
            score = sm.ratio()
            if score >= threshold:
                scored.append((score, _path_affinity(o_rel, n_rel), o_rel, n_rel))

    scored.sort(key=lambda x: (-x[0], -x[1][0], -x[1][1], x[2], x[3]))
    for score, _, o_rel, n_rel in scored:
        if o_rel in matched_old or n_rel in matched_new:
            continue
        pct = min(99, max(1, int(round(score * 100))))
        renames.append((o_rel, n_rel, pct))
        matched_old.add(o_rel)
        matched_new.add(n_rel)

    return renames, matched_old, matched_new


def generate_annotated_diff(
    old_rel: str | None,
    new_rel: str | None,
    old_lines: list[str],
    new_lines: list[str],
    lang: str,
    context: int,
    grep_rx: re.Pattern[str] | None,
) -> tuple[str, int, int, int, list[str]]:
    from_label = f"a/{old_rel}" if old_rel else "/dev/null"
    to_label = f"b/{new_rel}" if new_rel else "/dev/null"

    raw_diff = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=from_label,
            tofile=to_label,
            n=context,
            lineterm="",
        )
    )
    if not raw_diff:
        return "", 0, 0, 0, []

    old_syms = build_symbol_index(old_lines, lang)
    new_syms = build_symbol_index(new_lines, lang)
    sym_group = LANG_SYMBOL_GROUP.get(lang)

    header_lines: list[str] = []
    hunks: list[tuple[str, list[str], str]] = []
    cur_hdr: str | None = None
    cur_body: list[str] = []
    cur_sym = ""

    for line in raw_diff:
        if cur_hdr is None and (line.startswith("--- ") or line.startswith("+++ ")):
            header_lines.append(line)
            continue
        m = HUNK_HDR_RE.match(line)
        if m:
            if cur_hdr is not None:
                hunks.append((cur_hdr, cur_body, cur_sym))
            o_start = int(m.group(1))
            n_start = int(m.group(3))
            sym = ""
            if o_start > 0 and old_syms:
                sym = old_syms[min(o_start - 1, len(old_syms) - 1)]
            if not sym and n_start > 0 and new_syms:
                sym = new_syms[min(n_start - 1, len(new_syms) - 1)]
            base_hdr = line.rstrip()
            cur_hdr = f"{base_hdr} {sym}" if (sym and not m.group(5).strip()) else base_hdr
            cur_body = []
            cur_sym = sym
        elif cur_hdr is not None:
            cur_body.append(line)

    if cur_hdr is not None:
        hunks.append((cur_hdr, cur_body, cur_sym))

    kept_hunks: list[tuple[str, list[str], str]] = []
    for hdr, body, sym in hunks:
        if grep_rx is not None:
            hit = any(
                grep_rx.search(ln[1:]) is not None
                for ln in body
                if ln.startswith(("+", "-"))
            )
            if not hit:
                continue
        kept_hunks.append((hdr, body, sym))

    if not kept_hunks:
        return "", 0, 0, 0, []

    added = 0
    deleted = 0
    touched_syms: list[str] = []
    seen_syms: set[str] = set()

    def _add_sym(s: str) -> None:
        if s and s not in seen_syms:
            seen_syms.add(s)
            touched_syms.append(s)

    out_lines: list[str] = list(header_lines)
    for hdr, body, enc_sym in kept_hunks:
        out_lines.append(hdr)
        _add_sym(enc_sym)
        for ln in body:
            out_lines.append(ln)
            if ln.startswith("+"):
                added += 1
                if sym_group:
                    s = extract_symbol_from_line(ln[1:], sym_group)
                    if s:
                        _add_sym(s)
            elif ln.startswith("-"):
                deleted += 1
                if sym_group:
                    s = extract_symbol_from_line(ln[1:], sym_group)
                    if s:
                        _add_sym(s)

    return "\n".join(out_lines) + "\n", added, deleted, len(kept_hunks), touched_syms


def compare_pair(
    rel_key: str,
    old_rel: str | None,
    old_path: Path | None,
    old_size: int,
    old_sha: str,
    new_rel: str | None,
    new_path: Path | None,
    new_size: int,
    new_sha: str,
    similarity: int | None,
    context: int,
    ignore_eol: bool,
    ignore_ws: bool,
    modified_only: bool,
    max_diff_bytes: int,
    max_diff_lines: int,
    grep_rx: re.Pattern[str] | None,
) -> DiffRecord | None:
    if similarity == 100 and old_rel is not None and new_rel is not None:
        assert new_path is not None
        is_bin = new_path.suffix.lower() in BINARY_EXTENSIONS
        magic = ""
        line_cnt = 0
        eol = ""
        if not is_bin and new_size <= max_diff_bytes:
            raw = new_path.read_bytes()
            dec = decode_text_strict(raw, new_path.suffix)
            if dec is None:
                is_bin = True
                magic = raw[:8].hex() or "empty"
            else:
                line_cnt = len(_split_lines_lf(dec[0]))
                eol = _detect_eol_style(dec[0])
        elif is_bin:
            with new_path.open("rb") as fh:
                magic = fh.read(8).hex() or "empty"
        if grep_rx is not None:
            return None
        return DiffRecord(
            rel_posix=new_rel,
            status="R",
            old_rel=old_rel,
            new_rel=new_rel,
            similarity=100,
            is_binary=is_bin,
            old_bytes=old_size,
            new_bytes=new_size,
            old_sha256=old_sha,
            new_sha256=new_sha,
            old_magic=magic,
            new_magic=magic,
            old_lines=line_cnt,
            new_lines=line_cnt,
            old_eol=eol,
            new_eol=eol,
            lang=detect_language(new_path),
            diff_skipped_reason="exact-move-100%",
        )

    old_raw: bytes | None = None
    new_raw: bytes | None = None
    old_too_big = old_path is not None and old_size > max_diff_bytes
    new_too_big = new_path is not None and new_size > max_diff_bytes

    old_is_bin = old_path is not None and old_path.suffix.lower() in BINARY_EXTENSIONS
    new_is_bin = new_path is not None and new_path.suffix.lower() in BINARY_EXTENSIONS
    old_magic = ""
    new_magic = ""

    if old_path is not None:
        if old_is_bin or old_too_big:
            with old_path.open("rb") as fh:
                sample = fh.read(8192)
                old_magic = sample[:8].hex() or "empty"
                if b"\x00" in sample:
                    old_is_bin = True
        else:
            old_raw = old_path.read_bytes()
            old_magic = old_raw[:8].hex() or "empty"

    if new_path is not None:
        if new_is_bin or new_too_big:
            with new_path.open("rb") as fh:
                sample = fh.read(8192)
                new_magic = sample[:8].hex() or "empty"
                if b"\x00" in sample:
                    new_is_bin = True
        else:
            new_raw = new_path.read_bytes()
            new_magic = new_raw[:8].hex() or "empty"

    old_dec = None if (old_raw is None or old_is_bin) else decode_text_strict(old_raw, old_path.suffix if old_path else "")
    new_dec = None if (new_raw is None or new_is_bin) else decode_text_strict(new_raw, new_path.suffix if new_path else "")

    if (old_raw is not None and old_dec is None) or (new_raw is not None and new_dec is None):
        old_is_bin = old_is_bin or (old_raw is not None and old_dec is None)
        new_is_bin = new_is_bin or (new_raw is not None and new_dec is None)

    ref_path = new_path or old_path
    assert ref_path is not None
    lang = detect_language(ref_path)

    if old_is_bin or new_is_bin:
        if grep_rx is not None:
            return None
        return DiffRecord(
            rel_posix=rel_key,
            status="B",
            old_rel=old_rel,
            new_rel=new_rel,
            similarity=similarity,
            is_binary=True,
            old_bytes=old_size,
            new_bytes=new_size,
            old_sha256=old_sha,
            new_sha256=new_sha,
            old_magic=old_magic,
            new_magic=new_magic,
            lang="binary",
            diff_skipped_reason="binary-asset",
        )

    if old_too_big or new_too_big:
        if grep_rx is not None:
            return None
        status = "R" if similarity is not None else ("M" if (old_path and new_path) else ("A" if new_path else "D"))
        return DiffRecord(
            rel_posix=rel_key,
            status=status,
            old_rel=old_rel,
            new_rel=new_rel,
            similarity=similarity,
            is_binary=False,
            old_bytes=old_size,
            new_bytes=new_size,
            old_sha256=old_sha,
            new_sha256=new_sha,
            lang=lang,
            diff_skipped_reason=f"exceeds --max-diff-bytes ({max_diff_bytes} B)",
        )

    old_text = old_dec[0] if old_dec is not None else ""
    new_text = new_dec[0] if new_dec is not None else ""
    old_eol = _detect_eol_style(old_text) if old_path else ""
    new_eol = _detect_eol_style(new_text) if new_path else ""
    old_lines = _split_lines_lf(old_text) if old_path else []
    new_lines = _split_lines_lf(new_text) if new_path else []

    if similarity is not None:
        status = "R"
    elif old_path and new_path:
        if old_lines == new_lines:
            if ignore_eol:
                return None
            status = "EOL"
        elif _normalize_ws_lines(old_text) == _normalize_ws_lines(new_text):
            if ignore_ws:
                return None
            status = "WS"
        else:
            status = "M"
    elif new_path:
        status = "A"
    else:
        status = "D"

    if status == "EOL":
        if grep_rx is not None:
            return None
        return DiffRecord(
            rel_posix=rel_key,
            status="EOL",
            old_rel=old_rel,
            new_rel=new_rel,
            old_bytes=old_size,
            new_bytes=new_size,
            old_sha256=old_sha,
            new_sha256=new_sha,
            old_lines=len(old_lines),
            new_lines=len(new_lines),
            old_eol=old_eol,
            new_eol=new_eol,
            lang=lang,
            diff_skipped_reason=f"eol-only ({old_eol} -> {new_eol})",
        )

    if len(old_lines) > max_diff_lines or len(new_lines) > max_diff_lines:
        if grep_rx is not None:
            return None
        return DiffRecord(
            rel_posix=rel_key,
            status=status,
            old_rel=old_rel,
            new_rel=new_rel,
            similarity=similarity,
            old_bytes=old_size,
            new_bytes=new_size,
            old_sha256=old_sha,
            new_sha256=new_sha,
            old_lines=len(old_lines),
            new_lines=len(new_lines),
            old_eol=old_eol,
            new_eol=new_eol,
            lang=lang,
            diff_skipped_reason=f"exceeds --max-diff-lines ({max_diff_lines})",
        )

    if modified_only and status in ("A", "D"):
        if grep_rx is not None:
            lines_to_check = new_lines if status == "A" else old_lines
            if not any(grep_rx.search(ln) for ln in lines_to_check):
                return None
        return DiffRecord(
            rel_posix=rel_key,
            status=status,
            old_rel=old_rel,
            new_rel=new_rel,
            old_bytes=old_size,
            new_bytes=new_size,
            old_sha256=old_sha,
            new_sha256=new_sha,
            old_lines=len(old_lines),
            new_lines=len(new_lines),
            old_eol=old_eol,
            new_eol=new_eol,
            lang=lang,
            added_lines=len(new_lines) if status == "A" else 0,
            deleted_lines=len(old_lines) if status == "D" else 0,
            diff_skipped_reason="omitted-by---modified-only",
        )

    diff_body, added, deleted, hunk_cnt, symbols = generate_annotated_diff(
        old_rel=old_rel,
        new_rel=new_rel,
        old_lines=old_lines,
        new_lines=new_lines,
        lang=lang,
        context=context,
        grep_rx=grep_rx,
    )
    if not diff_body:
        return None

    meta_header_lines = [
        f"diff --versiondiff a/{old_rel or new_rel} b/{new_rel or old_rel}",
    ]
    if status == "R" and old_rel and new_rel:
        meta_header_lines.append(f"similarity index {similarity}%")
        meta_header_lines.append(f"rename from {old_rel}")
        meta_header_lines.append(f"rename to {new_rel}")
    elif status == "A":
        meta_header_lines.append(f"new file ({new_size} B, {len(new_lines)} lines)")
    elif status == "D":
        meta_header_lines.append(f"deleted file ({old_size} B, {len(old_lines)} lines)")
    elif status == "WS":
        meta_header_lines.append("whitespace-only change")

    sha_old_short = old_sha[:12] if old_sha else "0" * 12
    sha_new_short = new_sha[:12] if new_sha else "0" * 12
    meta_header_lines.append(
        f"index {sha_old_short}..{sha_new_short} | status={status} | +{added} -{deleted} | hunks={hunk_cnt}"
    )
    full_diff = "\n".join(meta_header_lines) + "\n" + diff_body

    return DiffRecord(
        rel_posix=rel_key,
        status=status,
        old_rel=old_rel,
        new_rel=new_rel,
        similarity=similarity,
        is_binary=False,
        old_bytes=old_size,
        new_bytes=new_size,
        old_sha256=old_sha,
        new_sha256=new_sha,
        old_lines=len(old_lines),
        new_lines=len(new_lines),
        old_eol=old_eol,
        new_eol=new_eol,
        lang=lang,
        added_lines=added,
        deleted_lines=deleted,
        hunk_count=hunk_cnt,
        touched_symbols=symbols,
        diff_text=full_diff,
        est_diff_tokens=estimate_bpe_tokens(full_diff),
    )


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


def render_overview_md(
    old_root: Path,
    new_root: Path,
    out_dir: Path,
    records: list[DiffRecord],
    total_old_files: int,
    total_new_files: int,
    unchanged_count: int,
    elapsed_sec: float,
    repro_cmd: str,
    active_filters: list[str],
) -> str:
    old_lbl, new_lbl = describe_comparison(old_root, new_root)
    counts = {code: 0 for code in ALL_STATUS_CODES}
    tot_add = 0
    tot_del = 0
    tot_hunks = 0
    tot_diff_tokens = 0
    dir_stats: dict[str, list[int]] = {}

    for rec in records:
        counts[rec.status] = counts.get(rec.status, 0) + 1
        tot_add += rec.added_lines
        tot_del += rec.deleted_lines
        tot_hunks += rec.hunk_count
        tot_diff_tokens += rec.est_diff_tokens
        top_dir = rec.rel_posix.rsplit("/", 1)[0] if "/" in rec.rel_posix else "."
        st = dir_stats.setdefault(top_dir, [0, 0, 0])
        st[0] += 1
        st[1] += rec.added_lines
        st[2] += rec.deleted_lines

    lines: list[str] = [
        f"# VersionDiff Overview: `{old_lbl}` -> `{new_lbl}`",
        "",
        f"- **Old Tree**: `{old_root}` ({total_old_files} indexed files)",
        f"- **New Tree**: `{new_root}` ({total_new_files} indexed files)",
        f"- **Output Dir**: `{out_dir}`",
        f"- **Generated**: {_dt.datetime.now().isoformat(timespec='seconds')} ({elapsed_sec:.2f}s)",
        f"- **Reproduction**: `{repro_cmd}`",
    ]
    if active_filters:
        lines.append(f"- **Active Filters**: {', '.join(active_filters)}")

    lines.extend([
        "",
        "## Executive Summary",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Changed entries (total) | {len(records)} |",
        f"| Unchanged files | {unchanged_count} |",
        f"| Modified (`M`) | {counts['M']} |",
        f"| Added (`A`) | {counts['A']} |",
        f"| Deleted (`D`) | {counts['D']} |",
        f"| Renamed/Moved (`R`) | {counts['R']} |",
        f"| Binary changed (`B`) | {counts['B']} |",
        f"| EOL-only (`EOL`) | {counts['EOL']} |",
        f"| Whitespace-only (`WS`) | {counts['WS']} |",
        f"| Lines added (`+`) | +{tot_add} |",
        f"| Lines deleted (`-`) | -{tot_del} |",
        f"| Net line delta | {tot_add - tot_del:+d} |",
        f"| Total hunks | {tot_hunks} |",
        f"| Est. diff payload tokens | ~{tot_diff_tokens} |",
    ])

    if not records:
        lines.extend(["", "No differences matched the selected criteria."])
        return "\n".join(lines) + "\n"

    ranked_dirs = sorted(dir_stats.items(), key=lambda kv: (-(kv[1][1] + kv[1][2]), -kv[1][0], kv[0]))
    lines.extend([
        "",
        "## Directory Hotspots",
        "",
        "| Directory | Changed Files | +Added | -Deleted | Churn |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for d, (fc, a, dl) in ranked_dirs[:30]:
        lines.append(f"| `{d}` | {fc} | +{a} | -{dl} | {a + dl} |")
    if len(ranked_dirs) > 30:
        lines.append(f"| ... ({len(ranked_dirs) - 30} additional directories) | - | - | - | - |")

    ranked_files = sorted(
        records,
        key=lambda r: (-(r.added_lines + r.deleted_lines), r.status, r.rel_posix),
    )
    lines.extend([
        "",
        "## Changed Files (Ranked by Churn)",
        "",
        "| Status | Path | +Added | -Deleted | Hunks | Bytes (Old -> New) | Touched Symbols |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ])
    for rec in ranked_files:
        st_label = f"R{rec.similarity}" if (rec.status == "R" and rec.similarity is not None) else rec.status
        path_disp = (
            f"`{rec.old_rel}` -> `{rec.new_rel}`"
            if (rec.status == "R" and rec.old_rel and rec.new_rel)
            else f"`{rec.rel_posix}`"
        )
        sym_preview = ", ".join(rec.touched_symbols[:4])
        if len(rec.touched_symbols) > 4:
            sym_preview += f" (+{len(rec.touched_symbols) - 4})"
        if not sym_preview and rec.diff_skipped_reason:
            sym_preview = f"*{rec.diff_skipped_reason}*"
        sym_preview = sym_preview.replace("|", r"\|")
        lines.append(
            f"| `{st_label}` | {path_disp} | +{rec.added_lines} | -{rec.deleted_lines} | {rec.hunk_count} "
            f"| {rec.old_bytes} -> {rec.new_bytes} | {sym_preview or '-'} |"
        )

    renames = [r for r in records if r.status == "R"]
    if renames:
        lines.extend([
            "",
            "## Renames & Moves",
            "",
            "| Similarity | Old Path | New Path | Churn |",
            "| ---: | :--- | :--- | :--- |",
        ])
        for r in renames:
            lines.append(
                f"| {r.similarity}% | `{r.old_rel}` | `{r.new_rel}` | +{r.added_lines} / -{r.deleted_lines} |"
            )

    fmt_only = [r for r in records if r.status in ("EOL", "WS")]
    if fmt_only:
        lines.extend([
            "",
            "## Formatting-Only Changes (EOL / Whitespace)",
            "",
            "| Type | Path | Detail |",
            "| :--- | :--- | :--- |",
        ])
        for r in fmt_only:
            detail = f"{r.old_eol} -> {r.new_eol}" if r.status == "EOL" else f"+{r.added_lines} / -{r.deleted_lines} ws lines"
            lines.append(f"| `{r.status}` | `{r.rel_posix}` | {detail} |")

    bins = [r for r in records if r.is_binary]
    if bins:
        lines.extend([
            "",
            "## Binary Deltas",
            "",
            "| Status | Path | Old Bytes | New Bytes | Delta | Old SHA-256 (12) | New SHA-256 (12) |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
        ])
        for r in bins:
            delta = r.new_bytes - r.old_bytes
            lines.append(
                f"| `{r.status}` | `{r.rel_posix}` | {r.old_bytes} | {r.new_bytes} | {delta:+d} "
                f"| `{r.old_sha256[:12] or '-'}` | `{r.new_sha256[:12] or '-'}` |"
            )

    tree_str = render_ascii_tree([r.rel_posix for r in records])
    tree_fence = "`" * max(3, longest_backtick_run(tree_str) + 1)
    lines.extend([
        "",
        "## Changed File Topology",
        "",
        f"{tree_fence}text",
        tree_str,
        tree_fence,
        "",
    ])
    return "\n".join(lines)


def write_diff_outputs(
    out_dir: Path,
    old_root: Path,
    new_root: Path,
    records: list[DiffRecord],
    overview_md: str,
    total_old_files: int,
    total_new_files: int,
    unchanged_count: int,
    repro_cmd: str,
    flat: bool,
    summary_only: bool,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OVERVIEW_NAME).write_bytes(overview_md.encode("utf-8"))

    used_flat: set[str] = set()
    all_diff_chunks: list[str] = []

    if not summary_only:
        diffs_dir = out_dir / "diffs"
        diffs_dir.mkdir(parents=True, exist_ok=True)
        for rec in records:
            if not rec.diff_text:
                continue
            if flat:
                base_flat = rec.rel_posix.replace("/", "__") + ".diff"
                if base_flat in used_flat:
                    h = hashlib.sha256(rec.rel_posix.encode("utf-8")).hexdigest()[:6]
                    base_flat = f"{rec.rel_posix.replace('/', '__')}__{h}.diff"
                used_flat.add(base_flat)
                rel_diff_path = f"diffs/{base_flat}"
                dst = diffs_dir / base_flat
            else:
                rel_diff_path = f"diffs/{rec.rel_posix}.diff"
                dst = diffs_dir / Path(rec.rel_posix + ".diff")
                dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(rec.diff_text.encode("utf-8"))
            rec.diff_file_rel = rel_diff_path
            all_diff_chunks.append(rec.diff_text)

        (out_dir / ALL_DIFF_NAME).write_bytes("\n".join(all_diff_chunks).encode("utf-8"))

    manifest = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "reproduction_cmd": repro_cmd,
        "old_root": str(old_root),
        "new_root": str(new_root),
        "out_dir": str(out_dir),
        "totals": {
            "old_indexed_files": total_old_files,
            "new_indexed_files": total_new_files,
            "unchanged_files": unchanged_count,
            "changed_entries": len(records),
            "by_status": {c: sum(1 for r in records if r.status == c) for c in ALL_STATUS_CODES},
            "lines_added": sum(r.added_lines for r in records),
            "lines_deleted": sum(r.deleted_lines for r in records),
            "hunks": sum(r.hunk_count for r in records),
            "est_diff_tokens": sum(r.est_diff_tokens for r in records),
        },
        "entries": [
            {
                "rel_path": r.rel_posix,
                "status": r.status,
                "old_rel": r.old_rel,
                "new_rel": r.new_rel,
                "similarity": r.similarity,
                "is_binary": r.is_binary,
                "lang": r.lang,
                "old_bytes": r.old_bytes,
                "new_bytes": r.new_bytes,
                "old_sha256": r.old_sha256,
                "new_sha256": r.new_sha256,
                "old_lines": r.old_lines,
                "new_lines": r.new_lines,
                "old_eol": r.old_eol,
                "new_eol": r.new_eol,
                "added_lines": r.added_lines,
                "deleted_lines": r.deleted_lines,
                "hunk_count": r.hunk_count,
                "touched_symbols": r.touched_symbols,
                "diff_file": r.diff_file_rel,
                "diff_skipped_reason": r.diff_skipped_reason,
                "est_diff_tokens": r.est_diff_tokens,
            }
            for r in records
        ],
    }
    (out_dir / MANIFEST_NAME).write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=False) + "\n").encode("utf-8")
    )
    return out_dir

@dataclass
class PackItem:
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
    meta_note: str = ""
    is_overview: bool = False


@dataclass
class LedgerEntry:
    rel_posix: str
    status: str
    detail: str
    old_bytes: int
    new_bytes: int
    sha256: str


@dataclass
class PackSpec:
    index: int
    slug: str
    filename: str
    scope_lca: str
    items: list[PackItem] = field(default_factory=list)


def build_pack_items(
    overview_md: str,
    records: list[DiffRecord],
) -> tuple[list[PackItem], list[LedgerEntry]]:
    items: list[PackItem] = []
    ledger: list[LedgerEntry] = []

    def _make_item(rel: str, lang: str, text: str, meta_note: str = "", is_overview: bool = False) -> PackItem:
        raw = text.encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        line_count = text.count("\n") + (0 if not text or text.endswith("\n") else 1)
        has_eof_nl = text.endswith("\n")
        fence_len = max(3, longest_backtick_run(text) + 1)
        toks = estimate_bpe_tokens(text)
        header_overhead = len(rel.encode("utf-8")) + len(meta_note.encode("utf-8")) + 260 + (2 * fence_len) + len(lang)
        manifest_row_overhead = len(rel.encode("utf-8")) + 140
        pack_bytes = len(raw) + (0 if has_eof_nl else 1) + header_overhead + manifest_row_overhead
        pack_tokens = toks + 56
        return PackItem(
            rel_posix=rel,
            lang=lang,
            byte_len=len(raw),
            line_count=line_count,
            disk_sha256=digest,
            utf8_sha256=digest,
            encoding_note="utf-8",
            text=text,
            has_eof_nl=has_eof_nl,
            fence_len=fence_len,
            tokens=toks,
            pack_bytes=pack_bytes,
            pack_tokens=pack_tokens,
            meta_note=meta_note,
            is_overview=is_overview,
        )

    items.append(_make_item(OVERVIEW_NAME, "markdown", overview_md, meta_note="overview", is_overview=True))

    for rec in sorted(records, key=lambda r: r.rel_posix):
        if rec.diff_text:
            st_lbl = f"R{rec.similarity}" if (rec.status == "R" and rec.similarity is not None) else rec.status
            meta = f"{st_lbl} +{rec.added_lines}/-{rec.deleted_lines} hunks={rec.hunk_count}"
            items.append(_make_item(rec.rel_posix, "diff", rec.diff_text, meta_note=meta))
        else:
            detail = rec.diff_skipped_reason or rec.status
            if rec.status == "R" and rec.old_rel and rec.new_rel:
                detail = f"move {rec.old_rel} -> {rec.new_rel} ({rec.similarity}%)"
            ledger.append(
                LedgerEntry(
                    rel_posix=rec.rel_posix,
                    status=rec.status,
                    detail=detail,
                    old_bytes=rec.old_bytes,
                    new_bytes=rec.new_bytes,
                    sha256=rec.new_sha256 or rec.old_sha256 or "-",
                )
            )

    return items, ledger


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
    items: list[PackItem],
    k: int,
    b_ceil: float,
    t_ceil: float,
) -> tuple[float, list[list[PackItem]]]:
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
        max(sum(b_weights[s:e]) / b_ceil, sum(t_weights[s:e]) / t_ceil)
        for s, e in smoothed
    )
    groups = [items[s:e] for s, e in smoothed]
    return peak, groups


def _solve_lpt_packs(
    items: list[PackItem],
    k: int,
    b_ceil: float,
    t_ceil: float,
) -> tuple[float, list[list[PackItem]]]:
    order = sorted(
        items,
        key=lambda it: (-max(it.pack_bytes / b_ceil, it.pack_tokens / t_ceil), it.rel_posix),
    )
    bins: list[list[PackItem]] = [[] for _ in range(k)]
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

    non_empty = [sorted(b, key=lambda it: (not it.is_overview, it.rel_posix)) for b in bins if b]
    non_empty.sort(key=lambda grp: (not grp[0].is_overview, grp[0].rel_posix))
    peak = max(
        max(sum(it.pack_bytes for it in grp) / b_ceil, sum(it.pack_tokens for it in grp) / t_ceil)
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


def partition_packs(
    pack_items: list[PackItem],
    ledger_items: list[LedgerEntry],
    max_packs: int,
    max_pack_bytes: int,
    max_pack_tokens: int,
    allow_overflow: bool,
    ext: str,
    extra_fixed_bytes: int = 0,
) -> tuple[list[PackSpec], str]:
    ledger_overhead = min(len(ledger_items), 64) * 160
    fixed_bytes = 2600 + 120 * max_packs + ledger_overhead + extra_fixed_bytes
    fixed_tokens = 480 + 30 * max_packs

    eff_b_ceil = float(max(max_pack_bytes - fixed_bytes, 1024))
    eff_t_ceil = float(max(max_pack_tokens - fixed_tokens, max_pack_tokens // 2, 256))

    oversized = [it for it in pack_items if it.pack_bytes > eff_b_ceil or it.pack_tokens > eff_t_ceil]
    if oversized and not allow_overflow:
        details = ", ".join(
            f"{it.rel_posix} ({it.byte_len} B / ~{it.tokens} tok)" for it in oversized[:5]
        )
        raise SystemExit(
            f"Single diff payload exceeds per-pack ceiling ({max_pack_bytes} B / {max_pack_tokens} tok): {details}. "
            f"Increase --max-pack-bytes / --max-pack-tokens, use --modified-only, or pass --allow-overflow."
        )

    k_cap = min(max_packs, len(pack_items))
    chosen_groups: list[list[PackItem]] | None = None
    strategy = "contiguous"

    for k in range(1, k_cap + 1):
        peak, groups = _solve_contiguous_minimax(pack_items, k, eff_b_ceil, eff_t_ceil)
        if peak <= 1.0 + 1e-9:
            chosen_groups = groups
            strategy = "contiguous"
            break

    if chosen_groups is None:
        for k in range(1, k_cap + 1):
            peak, groups = _solve_lpt_packs(pack_items, k, eff_b_ceil, eff_t_ceil)
            if peak <= 1.0 + 1e-9:
                chosen_groups = groups
                strategy = "lpt"
                break

    if chosen_groups is None:
        total_b = sum(it.pack_bytes for it in pack_items)
        total_t = sum(it.pack_tokens for it in pack_items)
        if not allow_overflow:
            raise SystemExit(
                f"Diff set ({len(pack_items)} payload items, {total_b} B framed, ~{total_t} tokens) "
                f"cannot fit inside {max_packs} packs at {max_pack_bytes} B / {max_pack_tokens} tok per pack. "
                f"Narrow with -f/--grep/--modified-only, raise ceilings, or pass --allow-overflow."
            )
        c_peak, c_groups = _solve_contiguous_minimax(pack_items, k_cap, eff_b_ceil, eff_t_ceil)
        l_peak, l_groups = _solve_lpt_packs(pack_items, k_cap, eff_b_ceil, eff_t_ceil)
        if l_peak < c_peak * 0.85:
            chosen_groups = l_groups
            strategy = "lpt-overflow"
        else:
            chosen_groups = c_groups
            strategy = "contiguous-overflow"

    used_slugs: dict[str, int] = {}
    specs: list[PackSpec] = []
    for idx, grp in enumerate(chosen_groups, start=1):
        diff_paths = [it.rel_posix for it in grp if not it.is_overview]
        lca = _lca_posix(diff_paths) if diff_paths else "."
        base_slug = "overview" if not diff_paths else ("root" if lca == "." else _slugify(lca))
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


def render_packs(
    comparison_label: str,
    specs: list[PackSpec],
    ledger_items: list[LedgerEntry],
    strategy: str,
) -> dict[str, str]:
    k_total = len(specs)
    atlas_rows = [
        "| Pack | Scope | Items | Bytes | Est. Tokens |",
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
            f"# VersionDiff Context Pack [{sp.index}/{k_total}]: {sp.slug}",
            "",
            f"- **Comparison**: {comparison_label}",
            f"- **Scope**: {sp.scope_lca}",
            f"- **Partition**: {strategy} (verbatim diffs, zero hunk truncation)",
            f"- **Items**: {len(sp.items)}",
            f"- **Diff Payload**: {p_bytes} bytes | ~{p_tokens} BPE tokens",
            f"- **Pack Digest**: {digest}",
            "",
            "## Global Pack Atlas",
            "",
            atlas_md,
        ]

        if sp.index == 1 and ledger_items:
            parts.extend([
                "",
                "## Non-Diffed Entries (Metadata / Binary / Move Ledger)",
                "",
                "| Status | Path | Bytes (Old -> New) | Detail | SHA-256 (16) |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for ld in ledger_items[:64]:
                det = ld.detail.replace("|", r"\|")
                parts.append(
                    f"| {ld.status} | {ld.rel_posix} | {ld.old_bytes} -> {ld.new_bytes} | {det} | {ld.sha256[:16]} |"
                )
            if len(ledger_items) > 64:
                parts.append(f"| ... ({len(ledger_items) - 64} additional ledger entries omitted) | - | - | - | - |")

        tree_str = render_ascii_tree([it.rel_posix for it in sp.items])
        tree_fence = "`" * max(3, longest_backtick_run(tree_str) + 1)
        parts.extend([
            "",
            "## Pack Topology & Diff Manifest",
            "",
            f"{tree_fence}text",
            tree_str,
            tree_fence,
            "",
            "| Order | Path | Meta | Bytes | Lines | Est. Tokens | SHA-256 |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | :--- |",
        ])
        for seq, it in enumerate(sp.items, start=1):
            parts.append(
                f"| {sp.index}.{seq} | {it.rel_posix} | {it.meta_note or '-'} | {it.byte_len} "
                f"| {it.line_count} | {it.tokens} | {it.utf8_sha256} |"
            )

        parts.extend(["", "## Source Payload", ""])
        for seq, it in enumerate(sp.items, start=1):
            fence = "`" * it.fence_len
            eof_flag = "yes" if it.has_eof_nl else "no"
            meta_seg = f" | **Meta**: {it.meta_note}" if it.meta_note else ""
            parts.append(f"### [{sp.index}.{seq}] {it.rel_posix}")
            parts.append(
                f"- **SHA-256**: {it.utf8_sha256} | **Disk-SHA-256**: {it.disk_sha256}"
                f" | **Encoding**: {it.encoding_note} | **Bytes**: {it.byte_len}"
                f" | **Lines**: {it.line_count} | **Fence**: {it.fence_len} | **EOF-NL**: {eof_flag}{meta_seg}"
            )
            parts.append("")
            body = it.text if it.has_eof_nl else (it.text + "\n")
            parts.append(f"{fence}{it.lang}\n{body}{fence}")
            parts.append("")

        rendered[sp.filename] = "\n".join(parts)

    return rendered


def verify_packs_in_ram(rendered: dict[str, str], pack_items: list[PackItem]) -> None:
    expected = {it.rel_posix: it for it in pack_items}
    seen: set[str] = set()

    for pname, content in rendered.items():
        pos = content.find("\n## Source Payload\n")
        if pos == -1 and expected:
            raise RuntimeError(f"Pack {pname} missing Source Payload section.")
        scan = content[pos:] if pos != -1 else ""
        cursor = 0

        while True:
            m = PAYLOAD_HDR_RE.search(scan, cursor)
            if m is None:
                break
            rel = m.group(2)
            rec_sha = m.group(3)
            fence_len = int(m.group(8))
            eof_nl = m.group(9) == "yes"

            if rel in seen:
                raise RuntimeError(f"Duplicate diff serialization: {rel}")
            if rel not in expected:
                raise RuntimeError(f"Unexpected item serialized in {pname}: {rel}")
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
                cursor = body_start + len(fence) + 1
            else:
                close_pos = scan.find(close_marker, body_start)
                if close_pos == -1:
                    if scan.endswith(f"\n{fence}"):
                        close_pos = len(scan) - len(fence) - 1
                        cursor = len(scan)
                    else:
                        raise RuntimeError(f"Missing closing fence for {rel} in {pname}")
                else:
                    cursor = close_pos + len(close_marker)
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
        raise RuntimeError(f"Mass conservation failure; missing items: {missing[:8]}")


def build_verified_packs(
    comparison_label: str,
    pack_items: list[PackItem],
    ledger_items: list[LedgerEntry],
    max_packs: int,
    max_pack_bytes: int,
    max_pack_tokens: int,
    allow_overflow: bool,
    ext: str,
) -> tuple[list[PackSpec], dict[str, str], str]:
    extra_fixed = 0
    for _ in range(5):
        specs, strategy = partition_packs(
            pack_items=pack_items,
            ledger_items=ledger_items,
            max_packs=max_packs,
            max_pack_bytes=max_pack_bytes,
            max_pack_tokens=max_pack_tokens,
            allow_overflow=allow_overflow,
            ext=ext,
            extra_fixed_bytes=extra_fixed,
        )
        rendered = render_packs(comparison_label, specs, ledger_items, strategy)
        if allow_overflow or not pack_items:
            verify_packs_in_ram(rendered, pack_items)
            return specs, rendered, strategy
        max_over = max(len(content.encode("utf-8")) - max_pack_bytes for content in rendered.values())
        if max_over <= 0:
            verify_packs_in_ram(rendered, pack_items)
            return specs, rendered, strategy
        extra_fixed += max_over + 512

    raise SystemExit(
        f"Rendered pack framing exceeded --max-pack-bytes ({max_pack_bytes} B). "
        f"Increase --max-pack-bytes or pass --allow-overflow."
    )


def _churn_bar(added: int, deleted: int, width: int = 18) -> str:
    total = added + deleted
    if total == 0:
        return ""
    scale = min(total, width)
    plus_n = round((added / total) * scale)
    minus_n = scale - plus_n
    if added > 0 and plus_n == 0:
        plus_n = 1
        minus_n = max(0, scale - 1)
    if deleted > 0 and minus_n == 0:
        minus_n = 1
        plus_n = max(0, scale - 1)
    return ("+" * plus_n) + ("-" * minus_n)


def print_terminal_summary(
    old_root: Path,
    new_root: Path,
    out_dir: Path,
    records: list[DiffRecord],
    unchanged: int,
    elapsed_sec: float,
    dry_run: bool,
    top_n: int = 25,
) -> None:
    prefix = "[dry-run] " if dry_run else ""
    counts = {c: sum(1 for r in records if r.status == c) for c in ALL_STATUS_CODES}
    tot_add = sum(r.added_lines for r in records)
    tot_del = sum(r.deleted_lines for r in records)
    tot_tok = sum(r.est_diff_tokens for r in records)

    print(f"{prefix}VersionDiff: {old_root}  ->  {new_root}")
    print(
        f"  Changed: {len(records)} | Unchanged: {unchanged} | "
        f"M={counts['M']} A={counts['A']} D={counts['D']} R={counts['R']} "
        f"B={counts['B']} EOL={counts['EOL']} WS={counts['WS']}"
    )
    print(f"  Churn: +{tot_add} / -{tot_del} (net {tot_add - tot_del:+d}) | ~{tot_tok} diff tokens | {elapsed_sec:.2f}s")
    if not dry_run:
        print(f"  Output: {out_dir}")

    if not records:
        print("  Trees are identical under current filters.")
        return

    ranked = sorted(records, key=lambda r: (-(r.added_lines + r.deleted_lines), r.status, r.rel_posix))
    shown = ranked[:top_n]
    print("")
    for r in shown:
        st = f"R{r.similarity}" if (r.status == "R" and r.similarity is not None) else r.status
        bar = _churn_bar(r.added_lines, r.deleted_lines)
        churn = (
            f"+{r.added_lines}/-{r.deleted_lines}"
            if (r.added_lines or r.deleted_lines)
            else (r.diff_skipped_reason or "-")
        )
        syms = f"  [{', '.join(r.touched_symbols[:3])}]" if r.touched_symbols else ""
        label = f"{r.old_rel} -> {r.new_rel}" if (r.status == "R" and r.old_rel and r.new_rel) else r.rel_posix
        print(f"  [{st:<4}] {label:<50} {churn:<16} {bar:<18}{syms}")
    if len(ranked) > top_n:
        print(f"  ... ({len(ranked) - top_n} more entries; see {OVERVIEW_NAME} / {MANIFEST_NAME})")


def _quote_arg(tok: str) -> str:
    if not tok or any(ch in tok for ch in ' \t\n"\''):
        return '"' + tok.replace('"', r'\"') + '"'
    return tok


def build_repro_cmd(
    script_name: str,
    raw_argv: list[str],
    orig_old: str | None,
    orig_new: str | None,
    old_root: Path,
    new_root: Path,
    interactive_used: bool,
    args: argparse.Namespace,
) -> str:
    if not interactive_used and orig_old is not None and orig_new is not None:
        replaced_old = False
        replaced_new = False
        tokens: list[str] = []
        for tok in raw_argv:
            if not replaced_old and tok == orig_old:
                tokens.append(str(old_root))
                replaced_old = True
            elif not replaced_new and tok == orig_new:
                tokens.append(str(new_root))
                replaced_new = True
            else:
                tokens.append(tok)
        return " ".join(_quote_arg(t) for t in ["python", script_name, *tokens])

    tokens = ["python", script_name, str(old_root), str(new_root)]
    for grp in args.files:
        tokens.append("-f")
        tokens.extend(grp)
    if args.pack:
        tokens.append("--pack")
    if args.name:
        tokens.extend(["--name", args.name])
    if args.timestamp:
        tokens.append("--timestamp")
    return " ".join(_quote_arg(t) for t in tokens)


def _prompt_if_missing(args: argparse.Namespace) -> bool:
    if args.old_dir and args.new_dir:
        return False
    if not sys.stdin.isatty():
        raise SystemExit("Both <old_dir> and <new_dir> are required in non-interactive mode.")
    print("VersionDiff Interactive Setup (leave optional prompts blank for defaults)")
    if not args.old_dir:
        args.old_dir = input("  Old / baseline folder: ").strip().strip('"').strip("'")
    if not args.new_dir:
        args.new_dir = input("  New / target folder  : ").strip().strip('"').strip("'")
    if not args.files:
        raw_filter = input("  Optional path/glob filter(s) (space-separated, or Enter for all): ").strip()
        if raw_filter:
            args.files.append(shlex.split(raw_filter, posix=False))
    if not args.pack:
        ans = input("  Build <=10 lossless LLM diff packs (--pack)? [y/N]: ").strip().lower()
        if ans in ("y", "yes"):
            args.pack = True
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name or "VersionDiff.py",
        description="Zero-dependency Git-free directory tree differ with symbol-annotated hunks, rename detection, and flat two-folder <=10-file LLM context packing.",
    )
    p.add_argument("old_dir", nargs="?", default=None, help="Baseline (old) directory path.")
    p.add_argument("new_dir", nargs="?", default=None, help="Target (new) directory path.")

    p.add_argument("--name", default=None, help=f"Optional suffix for flat sibling folders ({DEFAULT_OUT_DIR}_<name> / {DEFAULT_OUT_DIR}_<name>_Pack).")
    p.add_argument("--out", default=None, help=f"Flat diff output directory (default: <script_dir>/{DEFAULT_OUT_DIR}).")
    p.add_argument("--timestamp", action="store_true", help="Append _YYYYMMDD_HHMMSS to default flat folder names.")
    p.add_argument("--clean", action="store_true", help="Remove target diff output directory (can be run standalone without folder args).")
    p.add_argument("--flat", action="store_true", help="Write per-file diffs with flat filenames inside diffs/ instead of mirrored subdirectories.")
    p.add_argument("--summary-only", action="store_true", help=f"Write only {OVERVIEW_NAME} and {MANIFEST_NAME} (skip per-file diffs and {ALL_DIFF_NAME}).")
    p.add_argument("--stdout", action="store_true", help="Stream concatenated unified diffs to stdout after writing outputs.")
    p.add_argument("--dry-run", action="store_true", help="Analyze and preview diff summary/pack plan without writing files.")

    p.add_argument(
        "-f", "--file",
        dest="files",
        action="append",
        nargs="+",
        default=[],
        metavar="SPEC",
        help="Restrict diff to path(s), directory prefix(es), globs, suffixes, basenames, or @filelist.txt (repeatable).",
    )
    p.add_argument("--ext", action="append", nargs="+", default=[], help="Restrict diff to file extensions (e.g. .rs .toml).")
    p.add_argument("--status", default=None, help=f"Comma-separated status filter from: {','.join(ALL_STATUS_CODES)}.")
    p.add_argument("--grep", default=None, help="Keep only hunks whose changed (+/-) lines match this regex.")
    p.add_argument("-i", "--grep-ignore-case", action="store_true", help="Case-insensitive --grep matching.")
    p.add_argument("--modified-only", action="store_true", help="Emit diff bodies only for modified/renamed-edited files (omit full added/deleted file dumps).")
    p.add_argument("--exclude", action="append", nargs="+", default=[], help="Additional gitignore-style exclusion patterns.")
    p.add_argument("--exclude-dir", action="append", nargs="+", default=[], help="Additional directory names to skip during scan.")
    p.add_argument("--no-gitignore", action="store_true", help="Do not apply .gitignore/.ignore rules during tree scans.")
    p.add_argument("--no-default-excludes", action="store_true", help="Do not skip DEFAULT_IGNORE_DIRS (target, dist, build, etc.).")

    p.add_argument("-U", "--context", type=int, default=3, help="Number of unified diff context lines (default: 3).")
    p.add_argument("--ignore-eol", action="store_true", help="Ignore EOL-only (CRLF <-> LF) changes.")
    p.add_argument("--ignore-ws", action="store_true", help="Ignore whitespace-only changes (also ignores EOL-only).")
    p.add_argument("--no-renames", action="store_true", help="Disable both exact (R100) and fuzzy rename/move detection.")
    p.add_argument("--no-fuzzy-renames", action="store_true", help="Keep exact SHA-256 move detection (R100), disable fuzzy similarity matching.")
    p.add_argument("--rename-threshold", type=float, default=0.70, help="Similarity threshold 0.10-0.99 for fuzzy renames (default: 0.70).")
    p.add_argument("--rename-limit", type=int, default=250, help="Max unmatched files per side for fuzzy rename scan (default: 250).")
    p.add_argument("--max-diff-bytes", type=int, default=4 * 1024 * 1024, help="Max file size in bytes for text diffing (default: 4 MiB).")
    p.add_argument("--max-diff-lines", type=int, default=60_000, help="Max line count per file for text diffing (default: 60000).")
    p.add_argument("--workers", type=int, default=min(16, (os.cpu_count() or 4) * 2), help="Worker threads for hashing/diffing.")

    p.add_argument("--pack", action="store_true", help="Pack overview + verbatim diffs into <= --max-packs verified LLM context bundles.")
    p.add_argument("--pack-out", default=None, help=f"Flat packed context output directory (default: <script_dir>/{DEFAULT_PACK_DIR}).")
    p.add_argument("--pack-clean", action="store_true", help="Remove packed context directory (can be run standalone without folder args).")
    p.add_argument("--max-packs", type=int, default=10, help="Hard maximum number of output context packs (default: 10).")
    p.add_argument("--max-pack-bytes", type=int, default=512 * 1024, help="Hard byte ceiling per rendered pack (default: 524288).")
    p.add_argument("--max-pack-tokens", type=int, default=150_000, help="Estimated BPE token ceiling per pack (default: 150000).")
    p.add_argument("--pack-ext", choices=("md", "txt"), default="md", help="Packed context file extension (default: md).")
    p.add_argument("--allow-overflow", action="store_true", help="Relax per-pack byte/token ceilings while still enforcing <= --max-packs.")
    return p


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_arg_parser().parse_args(raw_argv)

    script_path = Path(__file__).resolve()
    script_dir = script_path.parent
    dir_suffix = build_dir_suffix(args.name, args.timestamp)

    out_dir = Path(args.out).resolve() if args.out else (script_dir / f"{DEFAULT_OUT_DIR}{dir_suffix}")
    pack_dir = (
        Path(args.pack_out).resolve()
        if args.pack_out
        else (script_dir / f"{DEFAULT_OUT_DIR}{dir_suffix}_Pack")
    )

    # Standalone cleanup mode when no comparison directories are supplied
    if not args.old_dir and not args.new_dir and (args.clean or args.pack_clean):
        validate_output_paths([script_dir], out_dir, pack_dir, do_pack=args.pack)
        if args.clean:
            if args.dry_run:
                print(f"[dry-run] Would remove: {out_dir}")
            else:
                removed = safe_remove_dir(out_dir, [script_dir])
                print(f"{'Removed' if removed else 'Already clean'}: {out_dir}")
        if args.pack_clean:
            if args.dry_run:
                print(f"[dry-run] Would remove: {pack_dir}")
            else:
                removed = safe_remove_dir(pack_dir, [script_dir])
                print(f"{'Removed' if removed else 'Already clean'}: {pack_dir}")
        return 0

    orig_old = args.old_dir
    orig_new = args.new_dir
    interactive_used = _prompt_if_missing(args)

    if not args.old_dir or not args.new_dir:
        raise SystemExit("Both <old_dir> and <new_dir> must be provided.")
    if args.context < 0:
        raise SystemExit("--context must be >= 0.")
    if args.max_packs < 1:
        raise SystemExit("--max-packs must be >= 1.")
    if args.max_pack_bytes < 4096:
        raise SystemExit("--max-pack-bytes must be >= 4096.")
    if args.max_pack_tokens < 512:
        raise SystemExit("--max-pack-tokens must be >= 512.")
    if not (0.10 <= args.rename_threshold <= 0.99):
        raise SystemExit("--rename-threshold must be between 0.10 and 0.99.")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1.")
    if args.grep_ignore_case and not args.grep:
        raise SystemExit("--grep-ignore-case requires --grep.")

    old_root = Path(args.old_dir).resolve()
    new_root = Path(args.new_dir).resolve()
    if not old_root.is_dir():
        raise SystemExit(f"Old directory does not exist: {old_root}")
    if not new_root.is_dir():
        raise SystemExit(f"New directory does not exist: {new_root}")

    protected_roots = [old_root, new_root, script_dir]
    validate_output_paths(protected_roots, out_dir, pack_dir, do_pack=args.pack)

    status_filter: set[str] | None = None
    if args.status:
        parsed = {s.strip().upper() for s in args.status.split(",") if s.strip()}
        invalid = parsed - set(ALL_STATUS_CODES)
        if invalid:
            raise SystemExit(
                f"Invalid --status code(s): {', '.join(sorted(invalid))}. Valid: {', '.join(ALL_STATUS_CODES)}"
            )
        status_filter = parsed

    grep_rx: re.Pattern[str] | None = None
    if args.grep:
        flags = re.IGNORECASE if args.grep_ignore_case else 0
        try:
            grep_rx = re.compile(args.grep, flags)
        except re.error as exc:
            raise SystemExit(f"Invalid --grep regex {args.grep!r}: {exc}") from exc

    flat_files = [item for group in args.files for item in group]
    flat_exts = [item for group in args.ext for item in group]
    flat_excludes = [item for group in args.exclude for item in group]
    flat_exclude_dirs = {item for group in args.exclude_dir for item in group}
    ext_filter = {(e if e.startswith(".") else f".{e}").lower() for e in flat_exts if e.strip()}

    if args.pack_clean and not args.dry_run:
        safe_remove_dir(pack_dir, protected_roots)

    excluded_abs_dirs = {
        out_dir.resolve(),
        pack_dir.resolve(),
        (script_dir / DEFAULT_OUT_DIR).resolve(),
        (script_dir / DEFAULT_PACK_DIR).resolve(),
    }

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_old = pool.submit(
            discover_tree_files,
            old_root,
            excluded_abs_dirs,
            script_path,
            flat_excludes,
            flat_exclude_dirs,
            not args.no_gitignore,
            not args.no_default_excludes,
        )
        f_new = pool.submit(
            discover_tree_files,
            new_root,
            excluded_abs_dirs,
            script_path,
            flat_excludes,
            flat_exclude_dirs,
            not args.no_gitignore,
            not args.no_default_excludes,
        )
        old_tree = f_old.result()
        new_tree = f_new.result()

    total_old_files = len(old_tree)
    total_new_files = len(new_tree)

    expanded_specs = expand_file_specs(flat_files, [Path.cwd(), new_root, old_root, script_dir]) if flat_files else []
    union_rels = sorted(set(old_tree.keys()) | set(new_tree.keys()))
    selected_rels, unmatched_specs = filter_rel_paths(union_rels, expanded_specs, ext_filter)
    for miss in unmatched_specs:
        print(f"WARNING: --file filter matched no paths: {miss}", file=sys.stderr)

    sel_old = {r: old_tree[r] for r in selected_rels if r in old_tree}
    sel_new = {r: new_tree[r] for r in selected_rels if r in new_tree}

    common_rels = sorted(set(sel_old) & set(sel_new))
    only_old_rels = sorted(set(sel_old) - set(sel_new))
    only_new_rels = sorted(set(sel_new) - set(sel_old))

    old_to_hash: dict[str, Path] = {r: sel_old[r] for r in common_rels}
    new_to_hash: dict[str, Path] = {r: sel_new[r] for r in common_rels}
    for r in only_old_rels:
        old_to_hash[r] = sel_old[r]
    for r in only_new_rels:
        new_to_hash[r] = sel_new[r]

    old_hashes = hash_paths_parallel(old_to_hash, workers=args.workers)
    new_hashes = hash_paths_parallel(new_to_hash, workers=args.workers)

    unchanged_count = 0
    work_items: list[tuple[str, str | None, Path | None, int, str, str | None, Path | None, int, str, int | None]] = []

    for r in common_rels:
        o_sz, o_sha = old_hashes[r]
        n_sz, n_sha = new_hashes[r]
        if o_sz == n_sz and o_sha == n_sha:
            unchanged_count += 1
            continue
        work_items.append((r, r, sel_old[r], o_sz, o_sha, r, sel_new[r], n_sz, n_sha, None))

    matched_old_ren: set[str] = set()
    matched_new_ren: set[str] = set()
    if not args.no_renames and only_old_rels and only_new_rels:
        only_old_meta = {r: (sel_old[r], old_hashes[r][0], old_hashes[r][1]) for r in only_old_rels}
        only_new_meta = {r: (sel_new[r], new_hashes[r][0], new_hashes[r][1]) for r in only_new_rels}
        renames, matched_old_ren, matched_new_ren = detect_renames(
            only_old=only_old_meta,
            only_new=only_new_meta,
            enable_fuzzy=not args.no_fuzzy_renames,
            threshold=args.rename_threshold,
            rename_limit=args.rename_limit,
            max_diff_bytes=args.max_diff_bytes,
        )
        for o_rel, n_rel, sim in renames:
            o_sz, o_sha = old_hashes[o_rel]
            n_sz, n_sha = new_hashes[n_rel]
            work_items.append((n_rel, o_rel, sel_old[o_rel], o_sz, o_sha, n_rel, sel_new[n_rel], n_sz, n_sha, sim))

    for r in only_old_rels:
        if r in matched_old_ren:
            continue
        o_sz, o_sha = old_hashes[r]
        work_items.append((r, r, sel_old[r], o_sz, o_sha, None, None, 0, "", None))

    for r in only_new_rels:
        if r in matched_new_ren:
            continue
        n_sz, n_sha = new_hashes[r]
        work_items.append((r, None, None, 0, "", r, sel_new[r], n_sz, n_sha, None))

    records: list[DiffRecord] = []
    eff_ignore_eol = args.ignore_eol or args.ignore_ws

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(
                compare_pair,
                rel_key, o_rel, o_path, o_sz, o_sha, n_rel, n_path, n_sz, n_sha, sim,
                args.context,
                eff_ignore_eol,
                args.ignore_ws,
                args.modified_only,
                args.max_diff_bytes,
                args.max_diff_lines,
                grep_rx,
            )
            for (rel_key, o_rel, o_path, o_sz, o_sha, n_rel, n_path, n_sz, n_sha, sim) in work_items
        ]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            if rec is None:
                continue
            if status_filter is not None and rec.status not in status_filter:
                continue
            records.append(rec)

    records.sort(key=lambda r: r.rel_posix)
    elapsed_sec = time.perf_counter() - t0

    active_filters: list[str] = []
    if expanded_specs:
        active_filters.append(f"files={len(expanded_specs)} spec(s)")
    if ext_filter:
        active_filters.append(f"ext={','.join(sorted(ext_filter))}")
    if status_filter:
        active_filters.append(f"status={','.join(sorted(status_filter))}")
    if args.grep:
        active_filters.append(f"grep=/{args.grep}/{'i' if args.grep_ignore_case else ''}")
    if args.modified_only:
        active_filters.append("modified-only")
    if args.ignore_ws:
        active_filters.append("ignore-ws")
    elif args.ignore_eol:
        active_filters.append("ignore-eol")

    repro_cmd = build_repro_cmd(
        script_name=script_path.name,
        raw_argv=raw_argv,
        orig_old=orig_old,
        orig_new=orig_new,
        old_root=old_root,
        new_root=new_root,
        interactive_used=interactive_used,
        args=args,
    )

    overview_md = render_overview_md(
        old_root=old_root,
        new_root=new_root,
        out_dir=out_dir,
        records=records,
        total_old_files=total_old_files,
        total_new_files=total_new_files,
        unchanged_count=unchanged_count,
        elapsed_sec=elapsed_sec,
        repro_cmd=repro_cmd,
        active_filters=active_filters,
    )

    if not args.dry_run:
        safe_remove_dir(out_dir, protected_roots)
        write_diff_outputs(
            out_dir=out_dir,
            old_root=old_root,
            new_root=new_root,
            records=records,
            overview_md=overview_md,
            total_old_files=total_old_files,
            total_new_files=total_new_files,
            unchanged_count=unchanged_count,
            repro_cmd=repro_cmd,
            flat=args.flat,
            summary_only=args.summary_only,
        )

    print_terminal_summary(
        old_root=old_root,
        new_root=new_root,
        out_dir=out_dir,
        records=records,
        unchanged=unchanged_count,
        elapsed_sec=elapsed_sec,
        dry_run=args.dry_run,
    )

    if args.pack:
        if not records:
            if not args.dry_run:
                safe_remove_dir(pack_dir, protected_roots)
            print("\nNo differences found to pack.")
        else:
            pack_items, ledger_items = build_pack_items(overview_md, records)
            old_lbl, new_lbl = describe_comparison(old_root, new_root)
            comparison_label = f"{old_lbl} -> {new_lbl}"
            specs, rendered, strategy = build_verified_packs(
                comparison_label=comparison_label,
                pack_items=pack_items,
                ledger_items=ledger_items,
                max_packs=args.max_packs,
                max_pack_bytes=args.max_pack_bytes,
                max_pack_tokens=args.max_pack_tokens,
                allow_overflow=args.allow_overflow,
                ext=args.pack_ext,
            )
            if not args.dry_run:
                safe_remove_dir(pack_dir, protected_roots)
                pack_dir.mkdir(parents=True, exist_ok=True)
                for fname, content in sorted(rendered.items()):
                    (pack_dir / fname).write_bytes(content.encode("utf-8"))

            tot_b = sum(len(c.encode("utf-8")) for c in rendered.values())
            tot_t = sum(it.tokens for it in pack_items)
            prefix = "[dry-run] " if args.dry_run else ""
            print(
                f"\n{prefix}Diff context pack ({strategy}) -> {pack_dir}: "
                f"{len(specs)}/{args.max_packs} pack(s), {len(pack_items)} payload item(s), "
                f"{len(ledger_items)} ledger entry(s), {tot_b} packed bytes (~{tot_t} tokens) | VERIFY: PASS"
            )
            for sp in specs:
                raw_b = len(rendered[sp.filename].encode("utf-8"))
                tok = sum(it.tokens for it in sp.items)
                print(f"  {sp.filename:<44} items={len(sp.items):<4} bytes={raw_b:<8} tokens=~{tok}")

    if args.stdout:
        print("")
        for rec in records:
            if rec.diff_text:
                sys.stdout.write(rec.diff_text)
                sys.stdout.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())