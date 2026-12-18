#!/usr/bin/env python3
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


DEFAULT_OUT_NAME = "Conducted_context"

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "bower_components",
    "dist",
    "build",
    "out",
    "target",
    ".next",
    ".nuxt",
    ".cache",
    ".parcel-cache",
    ".turbo",
    ".gradle",
    ".cargo",
    ".toolchains",
    "toolchains",
    "emsdk",
    "wasi-sdk",
    DEFAULT_OUT_NAME,
    "_context",
})

BINARY_EXTENSIONS: frozenset[str] = frozenset({
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst", ".7z", ".rar",
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib", ".exe", ".bin",
    ".elf", ".o", ".obj", ".a", ".lib", ".wasm", ".img", ".iso", ".uf2",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tiff",
    ".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a", ".opus",
    ".mp4", ".mkv", ".mov", ".avi", ".webm",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".sqlite", ".sqlite3", ".db", ".parquet", ".feather", ".npz", ".npy",
    ".pt", ".pth", ".onnx", ".safetensors", ".gguf",
})

LANG_BY_EXT: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".cu": "cuda", ".cuh": "cuda",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "jsx",
    ".ts": "typescript", ".tsx": "tsx",
    ".json": "json", ".jsonc": "json",
    ".s": "asm", ".S": "asm", ".asm": "asm",
    ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin",
    ".sh": "bash", ".bash": "bash", ".zsh": "zsh", ".ps1": "powershell",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss",
    ".md": "markdown", ".rst": "rst", ".txt": "text",
    ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".ini": "ini",
    ".sql": "sql", ".cmake": "cmake", ".ninja": "ninja", ".mk": "makefile",
    ".ld": "ld", ".lds": "ld",
}

FOUNDATION_FILENAMES: frozenset[str] = frozenset({
    "CMakeLists.txt", "Makefile", "GNUmakefile", "build.ninja",
    "pyproject.toml", "Cargo.toml", "package.json", "tsconfig.json",
})

TOKEN_SPLIT_RE = re.compile(
    r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+(?:\.\d+)?|[^\w\s]|\s+"
)
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")
PATH_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]{1,8})(?![A-Za-z0-9_./-])"
)
BACKTICK_RUN_RE = re.compile(r"`+")

C_KEYWORDS: frozenset[str] = frozenset({
    "if", "else", "for", "while", "switch", "case", "return", "sizeof",
    "typeof", "alignof", "static", "inline", "__attribute__", "extern",
})


@dataclass(frozen=True)
class IgnoreRule:
    base_dir: Path
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool


class IgnoreAutomaton:
    def __init__(self, anchor_root: Path, extra_patterns: Iterable[str]) -> None:
        self.anchor_root = anchor_root
        self.rules: list[IgnoreRule] = []
        self._seed_ancestor_gitignores(anchor_root)
        for pat in extra_patterns:
            compiled = self._compile_pattern(anchor_root, pat)
            if compiled is not None:
                self.rules.append(compiled)

    def _seed_ancestor_gitignores(self, start: Path) -> None:
        chain: list[Path] = []
        cur = start
        while True:
            chain.append(cur)
            if (cur / ".git").exists() or cur.parent == cur:
                break
            cur = cur.parent
        for directory in reversed(chain):
            if directory != start:
                self.load_dir_rules(directory)

    def load_dir_rules(self, directory: Path) -> None:
        for fname in (".gitignore", ".ignore"):
            fpath = directory / fname
            if fpath.is_file() and not fpath.is_symlink():
                try:
                    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                for raw in lines:
                    rule = self._compile_pattern(directory, raw)
                    if rule is not None:
                        self.rules.append(rule)

    @staticmethod
    def _compile_pattern(base_dir: Path, raw_line: str) -> IgnoreRule | None:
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
        regex = re.compile(f"{prefix}{rx_body}$")
        return IgnoreRule(base_dir=base_dir, regex=regex, negated=negated, dir_only=dir_only)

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
                cls_body = pat[i + 1 : j]
                if cls_body.startswith("!"):
                    cls_body = "^" + cls_body[1:]
                out.append(f"[{cls_body}]")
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


@dataclass
class BinaryRecord:
    rel_posix: str
    parent_posix: str
    byte_len: int
    magic_hex: str
    sha256: str


@dataclass
class FileRecord:
    idx: int
    rel_posix: str
    parent_posix: str
    lang: str
    byte_len: int
    line_count: int
    disk_sha256: str
    utf8_sha256: str
    encoding_note: str
    text: str
    has_eof_nl: bool
    max_backticks: int
    full_tokens: int
    ast_tokens: int = 0
    mode: str = "full"
    contracts: list[str] = field(default_factory=list)
    cli_flags: list[str] = field(default_factory=list)
    defined_symbols: set[str] = field(default_factory=set)
    raw_refs: list[str] = field(default_factory=list)
    katz: float = 1.0
    stratum: int = 2

    @property
    def active_tokens(self) -> int:
        return self.full_tokens if self.mode == "full" else self.ast_tokens


@dataclass
class IgnoredSummary:
    dir_count: int = 0
    file_count: int = 0
    byte_total: int = 0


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
    if ext in LANG_BY_EXT:
        return LANG_BY_EXT[ext]
    return LANG_BY_EXT.get(ext.lower(), "text")


def compute_stratum(rel_posix: str, lang: str) -> int:
    name = rel_posix.rsplit("/", 1)[-1]
    lower = rel_posix.lower()
    if "schema" in lower or "/contracts/" in lower or lower.startswith("contracts/"):
        return 0
    if name.endswith((".h", ".hpp", ".hh", ".cuh", ".pyi", ".d.ts")) or name in FOUNDATION_FILENAMES:
        return 0
    if lang == "json" or name in ("README.md", "setup.py"):
        return 1
    return 2


def stream_binary_digest(path: Path, max_hash_bytes: int = 256 * 1024 * 1024) -> tuple[int, str, str]:
    size = path.stat().st_size
    h = hashlib.sha256()
    magic = b""
    hashed = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            if len(magic) < 8:
                magic += chunk[: 8 - len(magic)]
            if size <= max_hash_bytes:
                h.update(chunk)
            else:
                hashed += len(chunk)
                if hashed <= 16 * 1024 * 1024:
                    h.update(chunk)
                else:
                    break
    digest = h.hexdigest() if size <= max_hash_bytes else f"partial16m:{h.hexdigest()[:48]}"
    return size, magic.hex(), digest


def classify_and_load_file(
    path: Path,
    rel_posix: str,
    parent_posix: str,
    max_text_bytes: int = 8 * 1024 * 1024,
) -> FileRecord | BinaryRecord:
    ext_lower = path.suffix.lower()
    st_size = path.stat().st_size
    if ext_lower in BINARY_EXTENSIONS or st_size > max_text_bytes:
        b_len, magic, sha = stream_binary_digest(path)
        return BinaryRecord(
            rel_posix=rel_posix,
            parent_posix=parent_posix,
            byte_len=b_len,
            magic_hex=magic or "empty",
            sha256=sha,
        )

    raw = path.read_bytes()
    disk_sha = hashlib.sha256(raw).hexdigest()
    if b"\x00" in raw:
        return BinaryRecord(
            rel_posix=rel_posix,
            parent_posix=parent_posix,
            byte_len=len(raw),
            magic_hex=raw[:8].hex() or "empty",
            sha256=disk_sha,
        )

    try:
        text = raw.decode("utf-8")
        utf8_sha = disk_sha
        enc_note = "utf-8"
    except UnicodeDecodeError:
        ctrl = sum(1 for b in raw if b < 32 and b not in (9, 10, 12, 13))
        if raw and (ctrl / len(raw)) > 0.02:
            return BinaryRecord(
                rel_posix=rel_posix,
                parent_posix=parent_posix,
                byte_len=len(raw),
                magic_hex=raw[:8].hex(),
                sha256=disk_sha,
            )
        text = raw.decode("latin-1")
        utf8_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        enc_note = "latin-1->utf-8"

    lang = detect_language(path)
    line_count = text.count("\n") + (0 if not text or text.endswith("\n") else 1)
    max_bt = longest_backtick_run(text)
    full_toks = estimate_bpe_tokens(text) + 28
    return FileRecord(
        idx=-1,
        rel_posix=rel_posix,
        parent_posix=parent_posix,
        lang=lang,
        byte_len=len(raw),
        line_count=line_count,
        disk_sha256=disk_sha,
        utf8_sha256=utf8_sha,
        encoding_note=enc_note,
        text=text,
        has_eof_nl=text.endswith("\n"),
        max_backticks=max_bt,
        full_tokens=full_toks,
        stratum=compute_stratum(rel_posix, lang),
    )


def _compact_ws(s: str, limit: int = 140) -> str:
    collapsed = " ".join(s.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def _strip_c_comments(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    i += 1
                    out.append(text[i])
                elif c == quote:
                    i += 1
                    break
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _format_py_args(args: ast.arguments) -> str:
    parts: list[str] = []
    pos = list(args.posonlyargs) + list(args.args)
    defaults_offset = len(pos) - len(args.defaults)
    for idx, arg in enumerate(pos):
        ann = f": {ast.unparse(arg.annotation)}" if arg.annotation else ""
        if idx >= defaults_offset:
            parts.append(f"{arg.arg}{ann}=...")
        else:
            parts.append(f"{arg.arg}{ann}")
    if args.vararg:
        ann = f": {ast.unparse(args.vararg.annotation)}" if args.vararg.annotation else ""
        parts.append(f"*{args.vararg.arg}{ann}")
    for idx, kw in enumerate(args.kwonlyargs):
        ann = f": {ast.unparse(kw.annotation)}" if kw.annotation else ""
        has_def = idx < len(args.kw_defaults) and args.kw_defaults[idx] is not None
        parts.append(f"{kw.arg}{ann}{'=...' if has_def else ''}")
    if args.kwarg:
        ann = f": {ast.unparse(args.kwarg.annotation)}" if args.kwarg.annotation else ""
        parts.append(f"**{args.kwarg.arg}{ann}")
    return ", ".join(parts)


def extract_python_contracts(rec: FileRecord) -> None:
    for m in PATH_LITERAL_RE.finditer(rec.text):
        rec.raw_refs.append(m.group(1))
    try:
        tree = ast.parse(rec.text)
    except SyntaxError:
        for m in re.finditer(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)", rec.text, re.M):
            rec.contracts.append(_compact_ws(f"def {m.group(1)}({m.group(2)})"))
            rec.defined_symbols.add(m.group(1))
        return

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                rec.raw_refs.append(alias.name.replace(".", "/"))
        elif isinstance(node, ast.ImportFrom):
            base = (node.module or "").replace(".", "/")
            if base:
                rec.raw_refs.append(base)
                for alias in node.names:
                    rec.raw_refs.append(f"{base}/{alias.name}")
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            methods: list[str] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not item.name.startswith("_") or item.name == "__init__":
                        methods.append(item.name)
            m_sfx = f" [{', '.join(methods[:8])}]" if methods else ""
            rec.contracts.append(_compact_ws(f"class {node.name}({bases}){m_sfx}" if bases else f"class {node.name}{m_sfx}"))
            rec.defined_symbols.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            sig = f"{prefix} {node.name}({_format_py_args(node.args)}){ret}"
            rec.contracts.append(_compact_ws(sig))
            if not node.name.startswith("_"):
                rec.defined_symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) >= 3:
                    rec.contracts.append(f"const {tgt.id}")
                    rec.defined_symbols.add(tgt.id)

    flags_seen: list[str] = []
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Import):
            for alias in sub.names:
                rec.raw_refs.append(alias.name.replace(".", "/"))
        elif isinstance(sub, ast.ImportFrom) and sub.module:
            rec.raw_refs.append(sub.module.replace(".", "/"))
        elif isinstance(sub, ast.Call):
            func_name = sub.func.attr if isinstance(sub.func, ast.Attribute) else (sub.func.id if isinstance(sub.func, ast.Name) else "")
            if func_name == "add_argument":
                for arg in sub.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                        if arg.value not in flags_seen:
                            flags_seen.append(arg.value)
    rec.cli_flags = flags_seen


def extract_c_contracts(rec: FileRecord) -> None:
    stripped = _strip_c_comments(rec.text)
    joined = stripped.replace("\\\r\n", " ").replace("\\\n", " ")

    non_pp_lines: list[str] = []
    macro_count = 0
    guard_count = 0
    for line in joined.splitlines():
        s = line.strip()
        if s.startswith("#"):
            m_inc = re.match(r'^#\s*include\s*[<"]([^>"]+)[>"]', s)
            if m_inc:
                rec.raw_refs.append(m_inc.group(1))
                continue
            m_def = re.match(r"^#\s*define\s+([A-Za-z_]\w*)(\([^)]*\))?(?:\s+(.+))?$", s)
            if m_def:
                mname, margs, mval = m_def.group(1), m_def.group(2) or "", (m_def.group(3) or "").strip()
                if mval or margs or not mname.endswith(("_H", "_H_", "_HPP", "_INCLUDED")):
                    rec.defined_symbols.add(mname)
                    if macro_count < 24:
                        rec.contracts.append(_compact_ws(f"#define {mname}{margs}" + (f" = {mval}" if mval and len(mval) <= 32 else "")))
                        macro_count += 1
                continue
            m_if = re.match(r"^#\s*if(?:n?def)?\s+(.+)$", s)
            if m_if and guard_count < 6:
                cond = m_if.group(1).strip()
                if not cond.endswith(("_H", "_H_", "_HPP", "_INCLUDED")):
                    rec.contracts.append(_compact_ws(f"#guard {cond}", 80))
                    guard_count += 1
        else:
            non_pp_lines.append(line)

    body = re.sub(r'\bextern\s+"C"\s*\{', "", "\n".join(non_pp_lines))
    depth = 0
    stmt_buf: list[str] = []
    pending_typedef_kind = ""
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch in ('"', "'"):
            quote = ch
            if depth == 0:
                stmt_buf.append(ch)
            i += 1
            while i < n:
                c = body[i]
                if depth == 0:
                    stmt_buf.append(c)
                if c == "\\" and i + 1 < n:
                    i += 1
                    if depth == 0:
                        stmt_buf.append(body[i])
                elif c == quote:
                    i += 1
                    break
                i += 1
            continue

        if ch == "{":
            if depth == 0:
                hdr = _compact_ws("".join(stmt_buf).strip(), 160)
                stmt_buf.clear()
                m_td = re.match(r"^typedef\s+(struct|enum|union)\b", hdr)
                if m_td:
                    pending_typedef_kind = m_td.group(1)
                else:
                    pending_typedef_kind = ""
                    m_st = re.match(r"^(struct|enum|union)\s+([A-Za-z_]\w*)$", hdr)
                    if m_st:
                        rec.contracts.append(f"{m_st.group(1)} {m_st.group(2)}")
                        rec.defined_symbols.add(m_st.group(2))
                    elif "(" in hdr and hdr.endswith(")") and "=" not in hdr:
                        m_fn = re.search(r"([A-Za-z_]\w*)\s*\([^()]*\)\s*$", hdr)
                        if m_fn and m_fn.group(1) not in C_KEYWORDS and not hdr.startswith("static "):
                            rec.contracts.append(_compact_ws(hdr))
                            rec.defined_symbols.add(m_fn.group(1))
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            tail = _compact_ws("".join(stmt_buf).strip(), 160)
            stmt_buf.clear()
            if pending_typedef_kind:
                alias = tail.lstrip("* ").split("[", 1)[0].strip()
                if re.match(r"^[A-Za-z_]\w*$", alias):
                    rec.contracts.append(f"typedef {pending_typedef_kind} {alias}")
                    rec.defined_symbols.add(alias)
                pending_typedef_kind = ""
            elif tail.startswith("typedef "):
                rec.contracts.append(tail)
                m_fp = re.search(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)", tail)
                m_al = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$", tail)
                sym = m_fp.group(1) if m_fp else (m_al.group(1) if m_al else "")
                if sym:
                    rec.defined_symbols.add(sym)
            elif "(" in tail and tail.endswith(")") and "=" not in tail:
                m_fn = re.search(r"([A-Za-z_]\w*)\s*\([^()]*\)\s*$", tail)
                if m_fn and m_fn.group(1) not in C_KEYWORDS and not tail.startswith("static "):
                    rec.contracts.append(tail)
                    rec.defined_symbols.add(m_fn.group(1))
        elif depth == 0:
            stmt_buf.append(ch)
        i += 1


def extract_js_contracts(rec: FileRecord) -> None:
    stripped = _strip_c_comments(rec.text)
    for m in re.finditer(r"""(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]""", stripped):
        rec.raw_refs.append(m.group(1))
    for m in re.finditer(r"""require\(\s*['"]([^'"]+)['"]\s*\)""", stripped):
        rec.raw_refs.append(m.group(1))
    for m in re.finditer(r"""fetch\(\s*[`'"]([^`'"]+)[`'"]""", stripped):
        route = m.group(1).split("${", 1)[0]
        if route:
            rec.contracts.append(_compact_ws(f"http {route}", 90))
    for m in re.finditer(
        r"^\s*(export\s+(?:default\s+)?)?(?:(async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)|class\s+([A-Za-z_$][\w$]*)(?:\s+extends\s+([A-Za-z0-9_$.]+))?|(?:const|let|interface|type)\s+([A-Za-z_$][\w$]*))",
        stripped,
        re.M,
    ):
        exported = bool(m.group(1))
        if m.group(3):
            fn_name, fn_args = m.group(3), m.group(4)
            pfx = "export " if exported else ""
            asy = "async " if m.group(2) else ""
            rec.contracts.append(_compact_ws(f"{pfx}{asy}function {fn_name}({fn_args})"))
            rec.defined_symbols.add(fn_name)
        elif m.group(5):
            cls_name, ext = m.group(5), m.group(6)
            pfx = "export " if exported else ""
            ext_s = f" extends {ext}" if ext else ""
            rec.contracts.append(_compact_ws(f"{pfx}class {cls_name}{ext_s}"))
            rec.defined_symbols.add(cls_name)
        elif m.group(7) and exported:
            sym = m.group(7)
            rec.contracts.append(f"export {sym}")
            rec.defined_symbols.add(sym)


def extract_json_contracts(rec: FileRecord) -> None:
    for m in PATH_LITERAL_RE.finditer(rec.text):
        rec.raw_refs.append(m.group(1))
    try:
        data = json.loads(rec.text)
    except json.JSONDecodeError:
        return
    if isinstance(data, dict):
        for meta_key in ("$id", "$schema", "title", "id", "name", "mcu", "arch", "concern", "bus"):
            val = data.get(meta_key)
            if isinstance(val, (str, int, float, bool)):
                rec.contracts.append(_compact_ws(f"{meta_key}: {val}", 100))
                if isinstance(val, str) and re.match(r"^[A-Za-z_]\w{3,}$", val):
                    rec.defined_symbols.add(val)
        top_keys = list(data.keys())
        if top_keys:
            rec.contracts.append(_compact_ws(f"keys: {', '.join(top_keys[:14])}", 120))
        props = data.get("properties")
        if isinstance(props, dict) and props:
            rec.contracts.append(_compact_ws(f"schema.properties: {', '.join(list(props.keys())[:14])}", 120))
        req = data.get("required")
        if isinstance(req, list) and req:
            rec.contracts.append(_compact_ws(f"schema.required: {', '.join(str(x) for x in req[:12])}", 120))

        def _walk_json(obj: object) -> None:
            if isinstance(obj, dict):
                ref = obj.get("$ref")
                if isinstance(ref, str):
                    rec.raw_refs.append(ref.split("#", 1)[0])
                for k, v in obj.items():
                    if k in ("prefix", "symbol", "driver", "contract", "header") and isinstance(v, str):
                        rec.raw_refs.append(v)
                        if re.match(r"^[A-Za-z_]\w{3,}$", v):
                            rec.defined_symbols.add(v)
                    _walk_json(v)
            elif isinstance(obj, list):
                for item in obj[:64]:
                    _walk_json(item)

        _walk_json(data)


def extract_generic_contracts(rec: FileRecord) -> None:
    for m in PATH_LITERAL_RE.finditer(rec.text):
        rec.raw_refs.append(m.group(1))
    if rec.lang == "asm":
        for m in re.finditer(r"^\s*\.(?:globl|global)\s+([A-Za-z_][\w.]*)", rec.text, re.M):
            sym = m.group(1)
            rec.contracts.append(f".global {sym}")
            rec.defined_symbols.add(sym)
        for m in re.finditer(r"^([A-Za-z_][\w.]*):", rec.text, re.M):
            if len(rec.contracts) < 20:
                rec.contracts.append(f"label {m.group(1)}")
    elif rec.lang == "html":
        for m in re.finditer(r"""<(?:script[^>]+src|link[^>]+href)=['"]([^'"]+)['"]""", rec.text, re.I):
            rec.raw_refs.append(m.group(1))
        ids = re.findall(r"""\bid=['"]([A-Za-z0-9_-]+)['"]""", rec.text)
        if ids:
            rec.contracts.append(_compact_ws(f"dom.ids: {', '.join(ids[:14])}", 120))
    elif rec.lang in ("css", "scss"):
        vars_found = sorted(set(re.findall(r"(--[A-Za-z0-9_-]+)\s*:", rec.text)))
        if vars_found:
            rec.contracts.append(_compact_ws(f"css.vars: {', '.join(vars_found[:12])}", 120))
    elif rec.lang == "markdown":
        for m in re.finditer(r"^(#{1,3})\s+(.+)$", rec.text, re.M):
            if len(rec.contracts) < 12:
                rec.contracts.append(_compact_ws(f"{m.group(1)} {m.group(2).strip()}", 100))
    elif rec.lang == "rust":
        for m in re.finditer(r"^\s*pub\s+(?:async\s+)?(fn|struct|enum|trait|type)\s+([A-Za-z_]\w*)", rec.text, re.M):
            rec.contracts.append(f"pub {m.group(1)} {m.group(2)}")
            rec.defined_symbols.add(m.group(2))
    elif rec.lang == "go":
        for m in re.finditer(r"^\s*(?:func|type)\s+([A-Z]\w*)", rec.text, re.M):
            rec.contracts.append(f"export {m.group(1)}")
            rec.defined_symbols.add(m.group(1))


def populate_contracts(files: list[FileRecord]) -> None:
    for rec in files:
        if rec.lang == "python":
            extract_python_contracts(rec)
        elif rec.lang in ("c", "cpp", "cuda"):
            extract_c_contracts(rec)
        elif rec.lang in ("javascript", "jsx", "typescript", "tsx"):
            extract_js_contracts(rec)
        elif rec.lang == "json":
            extract_json_contracts(rec)
        else:
            extract_generic_contracts(rec)

        sig_preview = "\n".join(rec.contracts[:32]) + "\n" + " ".join(rec.cli_flags)
        rec.ast_tokens = estimate_bpe_tokens(sig_preview) + 32


def _common_prefix_depth(a_posix: str, b_posix: str) -> int:
    pa = a_posix.split("/")[:-1]
    pb = b_posix.split("/")[:-1]
    d = 0
    for xa, xb in zip(pa, pb):
        if xa == xb:
            d += 1
        else:
            break
    return d


def build_reference_graph(files: list[FileRecord]) -> dict[tuple[int, int], float]:
    n = len(files)
    if n <= 1:
        return {}

    exact_map: dict[str, int] = {}
    stem_map: dict[str, list[int]] = {}
    basename_map: dict[str, list[int]] = {}
    symbol_owners: dict[str, list[int]] = {}

    for rec in files:
        exact_map[rec.rel_posix] = rec.idx
        no_ext = rec.rel_posix.rsplit(".", 1)[0]
        stem_map.setdefault(no_ext, []).append(rec.idx)
        base = rec.rel_posix.rsplit("/", 1)[-1]
        basename_map.setdefault(base, []).append(rec.idx)
        base_stem = base.rsplit(".", 1)[0]
        basename_map.setdefault(base_stem, []).append(rec.idx)
        for sym in rec.defined_symbols:
            if len(sym) >= 4:
                symbol_owners.setdefault(sym, []).append(rec.idx)

    edges: dict[tuple[int, int], float] = {}

    def _resolve_ref(src: FileRecord, raw_ref: str) -> int | None:
        cleaned = raw_ref.strip().split("?", 1)[0].split("#", 1)[0]
        if not cleaned or "://" in cleaned:
            return None
        if cleaned.startswith("./") or cleaned.startswith("../"):
            parent_parts = [] if src.parent_posix == "." else src.parent_posix.split("/")
            for seg in cleaned.split("/"):
                if seg in ("", "."):
                    continue
                if seg == "..":
                    if parent_parts:
                        parent_parts.pop()
                else:
                    parent_parts.append(seg)
            norm = "/".join(parent_parts)
        else:
            norm = cleaned.lstrip("/")

        if norm in exact_map and exact_map[norm] != src.idx:
            return exact_map[norm]
        if norm in stem_map:
            cands = [j for j in stem_map[norm] if j != src.idx]
            if cands:
                return max(cands, key=lambda j: _common_prefix_depth(src.rel_posix, files[j].rel_posix))

        suffix = "/" + norm
        sfx_matches = [rec.idx for rec in files if rec.idx != src.idx and (rec.rel_posix.endswith(suffix) or rec.rel_posix.rsplit(".", 1)[0].endswith(suffix))]
        if sfx_matches:
            return max(sfx_matches, key=lambda j: _common_prefix_depth(src.rel_posix, files[j].rel_posix))

        leaf = norm.rsplit("/", 1)[-1]
        if leaf in basename_map:
            cands = [j for j in basename_map[leaf] if j != src.idx]
            if len(cands) == 1:
                return cands[0]
            if cands:
                return max(cands, key=lambda j: _common_prefix_depth(src.rel_posix, files[j].rel_posix))
        return None

    for src in files:
        seen_targets: set[int] = set()
        for r in src.raw_refs:
            tgt = _resolve_ref(src, r)
            if tgt is not None and tgt not in seen_targets:
                seen_targets.add(tgt)
                edges[(src.idx, tgt)] = edges.get((src.idx, tgt), 0.0) + 5.0

        sym_Bonus: dict[int, float] = {}
        for m in IDENT_RE.finditer(src.text):
            ident = m.group(0)
            owners = symbol_owners.get(ident)
            if owners and len(owners) <= 4:
                for owner_idx in owners:
                    if owner_idx != src.idx:
                        cur = sym_Bonus.get(owner_idx, 0.0)
                        if cur < 6.0:
                            sym_Bonus[owner_idx] = min(6.0, cur + 1.5)
        for tgt_idx, w in sym_Bonus.items():
            edges[(src.idx, tgt_idx)] = edges.get((src.idx, tgt_idx), 0.0) + w

    return edges


def compute_katz_and_budget(
    files: list[FileRecord],
    edges: dict[tuple[int, int], float],
    max_tokens: int,
    force_full: bool,
) -> None:
    n = len(files)
    if n == 0:
        return

    in_adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    out_sum = [0.0] * n
    in_sum = [0.0] * n
    for (u, v), w in edges.items():
        in_adj[v].append((u, w))
        out_sum[u] += w
        in_sum[v] += w

    rho_bound = max(1.0, max(out_sum, default=1.0), max(in_sum, default=1.0))
    alpha = 0.85 / rho_bound
    c = [1.0] * n
    for _ in range(40):
        nxt = [1.0 + alpha * sum(w * c[u] for u, w in in_adj[i]) for i in range(n)]
        diff = max(abs(nxt[i] - c[i]) for i in range(n))
        c = nxt
        if diff < 1e-6:
            break

    c_max = max(c) if c else 1.0
    for i, rec in enumerate(files):
        rec.katz = c[i] / c_max if c_max > 0 else 1.0

    if force_full:
        for rec in files:
            rec.mode = "full"
        return

    total_full = sum(rec.full_tokens for rec in files) + 512 * min(10, n)
    if total_full <= max_tokens:
        return

    ranked = sorted(
        files,
        key=lambda r: (-r.stratum, r.katz, -len(r.contracts), r.rel_posix),
    )
    running = total_full
    for rec in ranked:
        if running <= max_tokens:
            break
        saved = rec.full_tokens - rec.ast_tokens
        if saved > 0:
            rec.mode = "ast"
            running -= saved


@dataclass
class DirNode:
    node_id: int
    rel_dir: str
    depth: int
    direct_files: list[int] = field(default_factory=list)
    children: list[DirNode] = field(default_factory=list)
    locked_internal: bool = False
    direct_weight: float = 0.0
    subtree_weight: float = 0.0
    subtree_files: set[int] = field(default_factory=set)
    kappa: float = 0.0


@dataclass(frozen=True)
class DPState:
    max_closed: float
    sum_sq: float
    cut_pen: float
    open_w: float
    open_n: int
    cuts: tuple[int, ...]


@dataclass
class DomainCandidate:
    k: int
    phi_max: float
    phi_reg: float
    shards: list[list[int]]


def build_domain_tree(
    domain_root_rel: str,
    file_indices: list[int],
    files: list[FileRecord],
    edges: dict[tuple[int, int], float],
    compact_prefixes: set[str],
    no_split: bool,
) -> DirNode:
    is_shallow_root = domain_root_rel == "__ROOT__"
    base_rel = "." if is_shallow_root else domain_root_rel

    nodes_by_rel: dict[str, DirNode] = {}
    next_id = 0

    def _get_or_create(rel_d: str) -> DirNode:
        nonlocal next_id
        if rel_d in nodes_by_rel:
            return nodes_by_rel[rel_d]
        if rel_d == base_rel:
            depth = 0
        elif base_rel == ".":
            depth = len(rel_d.split("/"))
        else:
            suffix = rel_d[len(base_rel) :].lstrip("/")
            depth = len(suffix.split("/")) if suffix else 0
        locked = no_split or any(
            rel_d == cp or rel_d.startswith(cp + "/") for cp in compact_prefixes
        )
        nd = DirNode(node_id=next_id, rel_dir=rel_d, depth=depth, locked_internal=locked)
        next_id += 1
        nodes_by_rel[rel_d] = nd
        if rel_d != base_rel:
            parent_rel = rel_d.rsplit("/", 1)[0] if "/" in rel_d else "."
            parent_nd = _get_or_create(parent_rel)
            parent_nd.children.append(nd)
        return nd

    root_nd = _get_or_create(base_rel)
    if is_shallow_root:
        root_nd.locked_internal = True
        root_nd.direct_files = sorted(file_indices)
    else:
        for fi in file_indices:
            p_rel = files[fi].parent_posix
            target_rel = base_rel if (p_rel == base_rel or not (base_rel == "." or p_rel.startswith(base_rel + "/"))) else p_rel
            nd = _get_or_create(target_rel)
            nd.direct_files.append(fi)

    def _finalize(u: DirNode) -> None:
        u.children.sort(key=lambda c: c.rel_dir)
        kept: list[DirNode] = []
        u.direct_files.sort()
        u.direct_weight = float(sum(files[fi].active_tokens for fi in u.direct_files))
        u.subtree_files = set(u.direct_files)
        u.subtree_weight = u.direct_weight
        for ch in u.children:
            _finalize(ch)
            if ch.subtree_files:
                kept.append(ch)
                u.subtree_files |= ch.subtree_files
                u.subtree_weight += ch.subtree_weight
        u.children = kept

    _finalize(root_nd)

    all_nodes: list[DirNode] = []

    def _collect(u: DirNode) -> None:
        all_nodes.append(u)
        for ch in u.children:
            _collect(ch)

    _collect(root_nd)
    for nd in all_nodes:
        if nd is root_nd:
            continue
        sub = nd.subtree_files
        flux = 0.0
        for (a, b), w in edges.items():
            if (a in sub) ^ (b in sub):
                flux += w
        nd.kappa = flux

    return root_nd


def extract_tree_shards(root: DirNode, cut_ids: set[int]) -> list[list[int]]:
    shards: list[list[int]] = []

    def _dfs(u: DirNode) -> list[int]:
        acc = list(u.direct_files)
        for ch in u.children:
            ch_files = _dfs(ch)
            if ch.node_id in cut_ids:
                shards.append(sorted(ch_files))
            else:
                acc.extend(ch_files)
        return acc

    rem = _dfs(root)
    if rem:
        shards.append(sorted(rem))
    return shards


def fiedler_bisect_files(
    file_indices: list[int],
    files: list[FileRecord],
    edges: dict[tuple[int, int], float],
    min_files: int,
) -> tuple[list[int], list[int]] | None:
    m = len(file_indices)
    f_eff = max(1, min_files)
    if m < 2 * f_eff:
        return None

    local_pos = {fi: idx for idx, fi in enumerate(file_indices)}
    adj = [[1e-4 if i != j else 0.0 for j in range(m)] for i in range(m)]
    for i, fi in enumerate(file_indices):
        stem_i = files[fi].rel_posix.rsplit("/", 1)[-1].split("_", 1)[0]
        for j in range(i + 1, m):
            fj = file_indices[j]
            stem_j = files[fj].rel_posix.rsplit("/", 1)[-1].split("_", 1)[0]
            w = edges.get((fi, fj), 0.0) + edges.get((fj, fi), 0.0)
            if len(stem_i) >= 3 and stem_i == stem_j:
                w += 0.5
            adj[i][j] += w
            adj[j][i] += w

    deg = [sum(row) for row in adj]
    inv_sqrt_d = [1.0 / math.sqrt(d) if d > 0 else 0.0 for d in deg]

    u1 = [math.sqrt(d) for d in deg]
    u1_norm = math.sqrt(sum(v * v for v in u1)) or 1.0
    u1 = [v / u1_norm for v in u1]

    x = [((idx * 2654435761) % 997) / 997.0 - 0.5 for idx in range(m)]
    dot1 = sum(x[i] * u1[i] for i in range(m))
    x = [x[i] - dot1 * u1[i] for i in range(m)]
    x_norm = math.sqrt(sum(v * v for v in x))
    if x_norm < 1e-12:
        x = [1.0 if i == 0 else (-1.0 if i == 1 else 0.0) for i in range(m)]
        dot1 = sum(x[i] * u1[i] for i in range(m))
        x = [x[i] - dot1 * u1[i] for i in range(m)]
        x_norm = math.sqrt(sum(v * v for v in x)) or 1.0
    x = [v / x_norm for v in x]

    for _ in range(60):
        scaled = [x[j] * inv_sqrt_d[j] for j in range(m)]
        mx: list[float] = []
        for i in range(m):
            s = sum(adj[i][j] * scaled[j] for j in range(m))
            mx.append(x[i] + inv_sqrt_d[i] * s)
        proj = sum(mx[i] * u1[i] for i in range(m))
        mx = [mx[i] - proj * u1[i] for i in range(m)]
        norm = math.sqrt(sum(v * v for v in mx))
        if norm < 1e-12:
            break
        nxt = [v / norm for v in mx]
        if max(abs(nxt[i] - x[i]) for i in range(m)) < 1e-7:
            x = nxt
            break
        x = nxt

    fiedler = [x[i] * inv_sqrt_d[i] for i in range(m)]
    order = sorted(range(m), key=lambda i: (fiedler[i], files[file_indices[i]].rel_posix))

    weights = [float(files[file_indices[order[p]]].active_tokens) for p in range(m)]
    total_w = sum(weights) or 1.0

    best_score = float("inf")
    best_split = f_eff
    left_set: set[int] = set()
    left_w = 0.0
    vol_left = 0.0
    vol_total = sum(deg) or 1.0
    cut_val = 0.0

    in_left = [False] * m
    for pos in range(m - 1):
        u_local = order[pos]
        in_left[u_local] = True
        left_set.add(u_local)
        left_w += weights[pos]
        vol_left += deg[u_local]
        for v_local in range(m):
            if v_local != u_local:
                if in_left[v_local]:
                    cut_val -= adj[u_local][v_local]
                else:
                    cut_val += adj[u_local][v_local]

        left_cnt = pos + 1
        right_cnt = m - left_cnt
        if left_cnt < f_eff or right_cnt < f_eff:
            continue
        right_w = total_w - left_w
        denom = min(vol_left, vol_total - vol_left)
        conductance = cut_val / denom if denom > 1e-9 else 0.0
        imbalance = max(left_w, right_w) / total_w
        score = imbalance + 0.35 * conductance
        if score < best_score:
            best_score = score
            best_split = left_cnt

    part_a = sorted(file_indices[order[p]] for p in range(best_split))
    part_b = sorted(file_indices[order[p]] for p in range(best_split, m))
    return part_a, part_b


def solve_domain_dp(
    root: DirNode,
    files: list[FileRecord],
    edges: dict[tuple[int, int], float],
    k_limit: int,
    min_files: int,
    max_depth: int,
    gamma: float,
    beta: float = 0.45,
    leaf_token_ceil: float = 120000.0,
) -> dict[int, DomainCandidate]:
    total_files = len(root.subtree_files)
    if total_files == 0:
        return {}
    f_eff = max(1, min(min_files, total_files))

    all_kappas: list[float] = []

    def _gather_k(u: DirNode) -> None:
        for ch in u.children:
            all_kappas.append(ch.kappa)
            _gather_k(ch)

    _gather_k(root)
    z_kappa = max(1.0, max(all_kappas, default=1.0))
    eta = 0.18 * max(4000.0, root.subtree_weight * 0.5)

    def _edge_pen(v: DirNode) -> float:
        return eta * (v.kappa / z_kappa) * (gamma ** v.depth)

    def _prune_states(raw_states: list[DPState], c_val: int, subtree_max_w: float) -> list[DPState]:
        if len(raw_states) <= 1:
            return raw_states
        quantize = len(raw_states) > 512
        scale = 255.0 / max(1.0, subtree_max_w)
        buckets: dict[tuple[int, float], list[DPState]] = {}
        for st in raw_states:
            n_cap = min(f_eff, st.open_n)
            w_key = float(int(st.open_w * scale)) if quantize else round(st.open_w, 2)
            buckets.setdefault((n_cap, w_key), []).append(st)

        kept: list[DPState] = []
        for grp in buckets.values():
            grp.sort(
                key=lambda s: (
                    max(s.max_closed, s.open_w)
                    + beta * math.sqrt((s.sum_sq + s.open_w * s.open_w) / (c_val + 1))
                    + s.cut_pen
                )
            )
            frontier: list[DPState] = []
            for cand in grp:
                dominated = False
                for ex in frontier:
                    if (
                        ex.open_w <= cand.open_w + 1e-6
                        and ex.max_closed <= cand.max_closed + 1e-6
                        and ex.sum_sq <= cand.sum_sq + 1e-6
                        and ex.cut_pen <= cand.cut_pen + 1e-6
                    ):
                        dominated = True
                        break
                if not dominated:
                    frontier.append(cand)
                    if len(frontier) >= 4:
                        break
            kept.extend(frontier)
        return kept

    def _dp_node(u: DirNode) -> dict[int, list[DPState]]:
        table: dict[int, list[DPState]] = {
            0: [
                DPState(
                    max_closed=0.0,
                    sum_sq=0.0,
                    cut_pen=0.0,
                    open_w=u.direct_weight,
                    open_n=len(u.direct_files),
                    cuts=(),
                )
            ]
        }
        for ch in u.children:
            ch_table = _dp_node(ch)
            can_cut_ch = (not u.locked_internal) and (ch.depth <= max_depth)
            ch_pen = _edge_pen(ch)
            nxt_table: dict[int, list[DPState]] = {}

            for cu, u_states in table.items():
                for cv, v_states in ch_table.items():
                    c_merge = cu + cv
                    if c_merge <= k_limit - 1:
                        dest_m = nxt_table.setdefault(c_merge, [])
                        for su in u_states:
                            for sv in v_states:
                                dest_m.append(
                                    DPState(
                                        max_closed=max(su.max_closed, sv.max_closed),
                                        sum_sq=su.sum_sq + sv.sum_sq,
                                        cut_pen=su.cut_pen + sv.cut_pen,
                                        open_w=su.open_w + sv.open_w,
                                        open_n=su.open_n + sv.open_n,
                                        cuts=su.cuts + sv.cuts,
                                    )
                                )
                    c_cut = cu + cv + 1
                    if can_cut_ch and c_cut <= k_limit - 1:
                        dest_c = nxt_table.setdefault(c_cut, [])
                        for su in u_states:
                            for sv in v_states:
                                if sv.open_n >= f_eff:
                                    dest_c.append(
                                        DPState(
                                            max_closed=max(su.max_closed, sv.max_closed, sv.open_w),
                                            sum_sq=su.sum_sq + sv.sum_sq + sv.open_w * sv.open_w,
                                            cut_pen=su.cut_pen + sv.cut_pen + ch_pen,
                                            open_w=su.open_w,
                                            open_n=su.open_n,
                                            cuts=su.cuts + sv.cuts + (ch.node_id,),
                                        )
                                    )

            table = {
                c_val: _prune_states(st_list, c_val, u.subtree_weight)
                for c_val, st_list in nxt_table.items()
                if st_list
            }
        return table

    root_table = _dp_node(root)
    results: dict[int, DomainCandidate] = {}

    for c_val, st_list in root_table.items():
        k = c_val + 1
        if k > k_limit:
            continue
        best_cost = float("inf")
        best_cand: DomainCandidate | None = None
        for st in st_list:
            if st.open_n < f_eff:
                continue
            phi_max = max(st.max_closed, st.open_w)
            phi_reg = beta * math.sqrt((st.sum_sq + st.open_w * st.open_w) / k) + st.cut_pen
            total_c = phi_max + phi_reg
            if total_c < best_cost:
                best_cost = total_c
                shards = extract_tree_shards(root, set(st.cuts))
                best_cand = DomainCandidate(k=k, phi_max=phi_max, phi_reg=phi_reg, shards=shards)
        if best_cand is not None:
            results[k] = best_cand

    if not root.locked_internal and results:
        max_k_have = max(results.keys())
        cur_shards = [list(s) for s in results[max_k_have].shards]
        cur_pen = results[max_k_have].phi_reg - beta * math.sqrt(
            sum(sum(files[i].active_tokens for i in s) ** 2 for s in cur_shards) / max_k_have
        )
        while len(cur_shards) < k_limit:
            weights = [float(sum(files[i].active_tokens for i in s)) for s in cur_shards]
            heaviest_idx = max(range(len(cur_shards)), key=lambda idx: weights[idx])
            if weights[heaviest_idx] <= leaf_token_ceil:
                break
            bisected = fiedler_bisect_files(cur_shards[heaviest_idx], files, edges, f_eff)
            if bisected is None:
                break
            part_a, part_b = bisected
            set_a = set(part_a)
            set_b = set(part_b)
            cut_flux = sum(
                w for (u, v), w in edges.items() if (u in set_a and v in set_b) or (u in set_b and v in set_a)
            )
            cur_pen += eta * (cut_flux / z_kappa)
            cur_shards[heaviest_idx : heaviest_idx + 1] = [part_a, part_b]
            k_now = len(cur_shards)
            w_now = [float(sum(files[i].active_tokens for i in s)) for s in cur_shards]
            p_max = max(w_now)
            p_reg = beta * math.sqrt(sum(w * w for w in w_now) / k_now) + cur_pen
            results[k_now] = DomainCandidate(
                k=k_now,
                phi_max=p_max,
                phi_reg=p_reg,
                shards=[list(s) for s in cur_shards],
            )

    return results


def merge_excess_domains(
    domains: list[tuple[str, list[int]]],
    files: list[FileRecord],
    edges: dict[tuple[int, int], float],
    max_files: int,
) -> list[tuple[str, list[int]]]:
    active = [(name, list(idxs)) for name, idxs in domains]
    while len(active) > max_files:
        best_score = float("inf")
        best_pair = (0, 1)
        sets = [set(idxs) for _, idxs in active]
        weights = [float(sum(files[i].active_tokens for i in idxs)) for _, idxs in active]
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                si, sj = sets[i], sets[j]
                coupling = sum(
                    w for (u, v), w in edges.items() if (u in si and v in sj) or (u in sj and v in si)
                )
                score = weights[i] + weights[j] - 200.0 * coupling
                if score < best_score:
                    best_score = score
                    best_pair = (i, j)
        a, b = best_pair
        merged_name = f"{active[a][0]}+{active[b][0]}"
        merged_idxs = sorted(active[a][1] + active[b][1])
        active[a] = (merged_name, merged_idxs)
        active.pop(b)
    return active


def solve_master_allocation(
    domain_tables: list[dict[int, DomainCandidate]],
    max_files: int,
    mu_slot: float = 12000.0,
) -> list[DomainCandidate]:
    m = len(domain_tables)
    if m == 0:
        return []

    caps = sorted({cand.phi_max for tbl in domain_tables for cand in tbl.values()})
    best_global_cost = float("inf")
    best_choice: list[DomainCandidate] = []

    for cap in caps:
        dp: dict[int, tuple[float, list[DomainCandidate]]] = {0: (0.0, [])}
        feasible = True
        for r in range(m):
            nxt: dict[int, tuple[float, list[DomainCandidate]]] = {}
            valid_cands = [c for c in domain_tables[r].values() if c.phi_max <= cap + 1e-9]
            if not valid_cands:
                feasible = False
                break
            remaining_domains = m - 1 - r
            for used_slots, (acc_cost, chosen) in dp.items():
                for cand in valid_cands:
                    new_slots = used_slots + cand.k
                    if new_slots + remaining_domains > max_files:
                        continue
                    step_cost = 0.5 * cand.phi_max + cand.phi_reg + mu_slot * (cand.k - 1)
                    tot = acc_cost + step_cost
                    prev = nxt.get(new_slots)
                    if prev is None or tot < prev[0]:
                        nxt[new_slots] = (tot, chosen + [cand])
            if not nxt:
                feasible = False
                break
            dp = nxt

        if not feasible:
            continue
        for _, (sep_cost, chosen) in dp.items():
            full_cost = cap + sep_cost
            if full_cost < best_global_cost:
                best_global_cost = full_cost
                best_choice = chosen

    return best_choice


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
    return (cleaned[:64] or "bundle").lower()


@dataclass
class BundleSpec:
    index: int
    slug: str
    filename: str
    scope_lca: str
    file_indices: list[int]


def order_files_foundation_first(
    file_indices: list[int],
    files: list[FileRecord],
    edges: dict[tuple[int, int], float],
) -> list[int]:
    local_set = set(file_indices)
    depended_weight: dict[int, float] = {fi: 0.0 for fi in file_indices}
    for (src, tgt), w in edges.items():
        if src in local_set and tgt in local_set and src != tgt:
            depended_weight[tgt] += w

    return sorted(
        file_indices,
        key=lambda fi: (
            files[fi].stratum,
            -depended_weight[fi],
            -files[fi].katz,
            files[fi].rel_posix,
        ),
    )


def render_ascii_tree(rel_paths: list[str], empty_dirs: list[str]) -> str:
    tree: dict[str, dict] = {}
    for p in sorted(rel_paths):
        cur = tree
        parts = p.split("/")
        for seg in parts[:-1]:
            cur = cur.setdefault(seg + "/", {})
        cur.setdefault(parts[-1], {})
    for ed in sorted(empty_dirs):
        if ed == ".":
            continue
        cur = tree
        for seg in ed.split("/"):
            cur = cur.setdefault(seg + "/", {})

    lines: list[str] = ["."]

    def _emit(node: dict[str, dict], prefix: str) -> None:
        items = sorted(node.items(), key=lambda kv: (not kv[0].endswith("/"), kv[0]))
        total = len(items)
        for i, (name, child) in enumerate(items):
            last = i == total - 1
            conn = "└── " if last else "├── "
            tag = " (empty)" if name.endswith("/") and not child else ""
            lines.append(f"{prefix}{conn}{name}{tag}")
            if child:
                _emit(child, prefix + ("    " if last else "│   "))

    _emit(tree, "")
    return "\n".join(lines)


def synthesize_bundles(
    anchor_root: Path,
    bundles: list[BundleSpec],
    files: list[FileRecord],
    binaries: list[BinaryRecord],
    empty_dirs: list[str],
    ignored: IgnoredSummary,
    edges: dict[tuple[int, int], float],
) -> dict[str, str]:
    k_total = len(bundles)
    file_to_bundle: dict[int, int] = {}
    for b in bundles:
        for fi in b.file_indices:
            file_to_bundle[fi] = b.index

    bundle_matrix: dict[tuple[int, int], float] = {}
    for (u, v), w in edges.items():
        bu = file_to_bundle.get(u)
        bv = file_to_bundle.get(v)
        if bu is not None and bv is not None and bu != bv:
            bundle_matrix[(bu, bv)] = bundle_matrix.get((bu, bv), 0.0) + w

    atlas_rows: list[str] = [
        "| Bundle | Scope | Files | Verbatim | Est. Tokens | Bytes |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for b in bundles:
        b_files = [files[i] for i in b.file_indices]
        v_cnt = sum(1 for r in b_files if r.mode == "full")
        t_sum = sum(r.active_tokens for r in b_files)
        byte_sum = sum(r.byte_len for r in b_files)
        atlas_rows.append(
            f"| {b.filename} | {b.scope_lca} | {len(b_files)} | {v_cnt}/{len(b_files)} | {t_sum} | {byte_sum} |"
        )
    atlas_md = "\n".join(atlas_rows)

    coupling_items = [
        f"B{bu:02d}->{bv:02d}({w:.1f})"
        for (bu, bv), w in sorted(bundle_matrix.items(), key=lambda kv: (-kv[1], kv[0]))[:24]
    ]
    coupling_line = ", ".join(coupling_items) if coupling_items else "none (zero cross-bundle cuts)"

    rendered: dict[str, str] = {}

    for b in bundles:
        ordered_indices = order_files_foundation_first(b.file_indices, files, edges)
        b_records = [files[i] for i in ordered_indices]
        local_set = set(ordered_indices)

        bundle_sha = hashlib.sha256(
            "\n".join(f"{r.rel_posix}:{r.utf8_sha256}:{r.mode}" for r in b_records).encode("utf-8")
        ).hexdigest()

        b_tokens = sum(r.active_tokens for r in b_records)
        b_bytes = sum(r.byte_len for r in b_records)

        if b.scope_lca == ".":
            scoped_empty = [ed for ed in empty_dirs if "/" not in ed] if k_total > 1 else list(empty_dirs)
            scoped_bins = [bn for bn in binaries if bn.parent_posix == "."] if k_total > 1 else list(binaries)
        else:
            scoped_empty = [ed for ed in empty_dirs if ed == b.scope_lca or ed.startswith(b.scope_lca + "/")]
            scoped_bins = [
                bn for bn in binaries if bn.parent_posix == b.scope_lca or bn.parent_posix.startswith(b.scope_lca + "/")
            ]

        parts: list[str] = [
            f"# Context Bundle [{b.index}/{k_total}]: {b.slug}",
            "",
            f"- **Project Root**: {anchor_root.name}",
            f"- **Bundle Scope**: {b.scope_lca}",
            f"- **Files**: {len(b_records)} ({sum(1 for r in b_records if r.mode == 'full')} verbatim, {sum(1 for r in b_records if r.mode != 'full')} ast-only)",
            f"- **Payload**: {b_bytes} bytes | ~{b_tokens} BPE tokens",
            f"- **Bundle Digest**: {bundle_sha}",
            "",
            "## Global Routing Atlas",
            "",
            atlas_md,
            "",
            f"- **Cross-Bundle Coupling**: {coupling_line}",
        ]

        if b.index == 1:
            parts.extend([
                "",
                "### Repository Mass Conservation",
                "",
                f"- **Text Source Set**: {len(files)} files ({sum(r.byte_len for r in files)} bytes)",
                f"- **Binary Asset Set**: {len(binaries)} files ({sum(bn.byte_len for bn in binaries)} bytes)",
                f"- **Filtered/Ignored Set**: {ignored.dir_count} directories, {ignored.file_count} files ({ignored.byte_total} bytes)",
                f"- **Empty Tracked Directories**: {len(empty_dirs)}",
            ])
            if binaries:
                parts.extend([
                    "",
                    "| Binary Path | Bytes | Magic (8B) | SHA-256 |",
                    "| :--- | ---: | :--- | :--- |",
                ])
                for bn in sorted(binaries, key=lambda x: x.rel_posix)[:64]:
                    parts.append(f"| {bn.rel_posix} | {bn.byte_len} | {bn.magic_hex} | {bn.sha256} |")
                if len(binaries) > 64:
                    parts.append(f"| ... ({len(binaries) - 64} additional binary entries omitted) | - | - | - |")
        elif scoped_bins:
            parts.extend([
                "",
                "### Scoped Binary Assets",
                "",
                "| Binary Path | Bytes | Magic (8B) | SHA-256 |",
                "| :--- | ---: | :--- | :--- |",
            ])
            for bn in sorted(scoped_bins, key=lambda x: x.rel_posix)[:32]:
                parts.append(f"| {bn.rel_posix} | {bn.byte_len} | {bn.magic_hex} | {bn.sha256} |")

        tree_str = render_ascii_tree([r.rel_posix for r in b_records], scoped_empty)
        tree_fence = "`" * max(3, longest_backtick_run(tree_str) + 1)
        parts.extend([
            "",
            "## Subtree Topology & File Manifest",
            "",
            f"{tree_fence}text",
            tree_str,
            tree_fence,
            "",
            "| Order | Path | Mode | Bytes | Lines | Est. Tokens | Katz | SHA-256 |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ])
        for seq, rec in enumerate(b_records, start=1):
            parts.append(
                f"| {b.index}.{seq} | {rec.rel_posix} | {rec.mode} | {rec.byte_len} | {rec.line_count} | {rec.active_tokens} | {rec.katz:.3f} | {rec.utf8_sha256} |"
            )

        parts.extend(["", "## Internal Contract & Symbol Index", ""])
        has_internal = False
        for rec in b_records:
            if rec.contracts or rec.cli_flags:
                has_internal = True
                parts.append(f"- **{rec.rel_posix}**")
                if rec.cli_flags:
                    parts.append(f"  - flags: {', '.join(rec.cli_flags)}")
                for sig in rec.contracts[:20]:
                    parts.append(f"  - {sig}")
        if not has_internal:
            parts.append("- No static contract declarations extracted in this bundle.")

        ext_Closure: dict[int, tuple[float, list[str]]] = {}
        for src_i in ordered_indices:
            for (u, v), w in edges.items():
                if u == src_i and v not in local_set:
                    cur_w, callers = ext_Closure.get(v, (0.0, []))
                    callers.append(files[src_i].rel_posix)
                    ext_Closure[v] = (cur_w + w, callers)
                elif v == src_i and u not in local_set:
                    cur_w, callers = ext_Closure.get(u, (0.0, []))
                    ext_Closure[u] = (cur_w + 0.5 * w, callers)

        parts.extend(["", "## External Boundary Closure", ""])
        if ext_Closure:
            ranked_ext = sorted(ext_Closure.items(), key=lambda kv: (-kv[1][0], files[kv[0]].rel_posix))[:32]
            for ext_idx, (w_tot, callers) in ranked_ext:
                ext_rec = files[ext_idx]
                owner_b = bundles[file_to_bundle[ext_idx] - 1].filename
                caller_str = ", ".join(sorted(set(callers))[:4])
                role = f"referenced by {caller_str}" if callers else "inbound consumer"
                parts.append(f"- **{ext_rec.rel_posix}** ({owner_b}, {role}, weight={w_tot:.1f})")
                for sig in ext_rec.contracts[:12]:
                    parts.append(f"  - {sig}")
                if ext_rec.cli_flags:
                    parts.append(f"  - flags: {', '.join(ext_rec.cli_flags)}")
        else:
            parts.append("- Closed subsystem (zero unresolved external references).")

        parts.extend(["", "## Source Payload", ""])
        for seq, rec in enumerate(b_records, start=1):
            fence_len = max(3, rec.max_backticks + 1)
            fence = "`" * fence_len
            eof_flag = "yes" if rec.has_eof_nl else "no"
            parts.append(f"### [{b.index}.{seq}] {rec.rel_posix}")
            parts.append(
                f"- **SHA-256**: {rec.utf8_sha256} | **Disk-SHA-256**: {rec.disk_sha256} | **Encoding**: {rec.encoding_note} | **Bytes**: {rec.byte_len} | **Lines**: {rec.line_count} | **Mode**: {rec.mode} | **Fence**: {fence_len} | **EOF-NL**: {eof_flag}"
            )
            parts.append("")
            if rec.mode == "full":
                body = rec.text if rec.has_eof_nl else (rec.text + "\n")
                parts.append(f"{fence}{rec.lang}\n{body}{fence}")
            else:
                ast_summary = "\n".join(rec.contracts[:48]) or "(no top-level declarations)"
                s_fence = "`" * max(3, longest_backtick_run(ast_summary) + 1)
                parts.append(f"{s_fence}text\n{ast_summary}\n{s_fence}")
            parts.append("")

        rendered[b.filename] = "\n".join(parts)

    return rendered


PAYLOAD_HDR_RE = re.compile(
    r"^### \[(\d+\.\d+)\] (.+)\n- \*\*SHA-256\*\*: ([0-9a-f]{64}) \| \*\*Disk-SHA-256\*\*: ([0-9a-f]+)"
    r" \| \*\*Encoding\*\*: ([^|]+) \| \*\*Bytes\*\*: (\d+) \| \*\*Lines\*\*: (\d+)"
    r" \| \*\*Mode\*\*: (full|ast) \| \*\*Fence\*\*: (\d+) \| \*\*EOF-NL\*\*: (yes|no)\n\n",
    re.M,
)


def verify_bundles_in_ram(rendered: dict[str, str], files: list[FileRecord]) -> None:
    expected = {f.rel_posix: f for f in files}
    seen: set[str] = set()

    for b_name, content in rendered.items():
        source_sec_pos = content.find("\n## Source Payload\n")
        if source_sec_pos == -1 and expected:
            raise RuntimeError(f"Bundle {b_name} missing Source Payload section.")
        scan_region = content[source_sec_pos:] if source_sec_pos != -1 else ""

        for m in PAYLOAD_HDR_RE.finditer(scan_region):
            rel_path = m.group(2)
            rec_sha = m.group(3)
            mode = m.group(8)
            fence_len = int(m.group(9))
            eof_nl = m.group(10) == "yes"

            if rel_path in seen:
                raise RuntimeError(f"Duplicate file serialization detected: {rel_path}")
            if rel_path not in expected:
                raise RuntimeError(f"Unknown file serialized in {b_name}: {rel_path}")
            seen.add(rel_path)

            orig = expected[rel_path]
            if mode == "full":
                fence = "`" * fence_len
                if fence_len <= orig.max_backticks:
                    raise RuntimeError(f"Fence collision risk on {rel_path}")
                open_prefix = f"{fence}{orig.lang}\n"
                start = m.end()
                if not scan_region.startswith(open_prefix, start):
                    raise RuntimeError(f"Malformed opening fence for {rel_path} in {b_name}")
                body_start = start + len(open_prefix)
                close_marker = f"\n{fence}\n"
                if scan_region.startswith(f"{fence}\n", body_start):
                    extracted = ""
                else:
                    close_pos = scan_region.find(close_marker, body_start)
                    if close_pos == -1:
                        if scan_region.endswith(f"\n{fence}"):
                            close_pos = len(scan_region) - len(fence) - 1
                        else:
                            raise RuntimeError(f"Missing closing fence for {rel_path} in {b_name}")
                    extracted = scan_region[body_start : close_pos + 1]
                if not eof_nl:
                    if not extracted.endswith("\n"):
                        raise RuntimeError(f"EOF newline framing error on {rel_path}")
                    extracted = extracted[:-1]
                digest = hashlib.sha256(extracted.encode("utf-8")).hexdigest()
                if digest != orig.utf8_sha256 or digest != rec_sha:
                    raise RuntimeError(
                        f"Cryptographic round-trip mismatch for {rel_path}: got {digest}, expected {orig.utf8_sha256}"
                    )

    if seen != set(expected.keys()):
        missing = sorted(set(expected.keys()) - seen)
        raise RuntimeError(f"Mass conservation failure; missing files: {missing[:8]}")


def safe_remove_output_dir(out_dir: Path, anchor_root: Path) -> bool:
    if out_dir.is_symlink():
        raise RuntimeError(f"Refusing to remove symlinked output path: {out_dir}")
    if not out_dir.exists():
        return False
    if not out_dir.is_dir():
        raise RuntimeError(f"Output path exists and is not a directory: {out_dir}")

    res_out = out_dir.resolve()
    res_root = anchor_root.resolve()
    if res_out == Path(res_out.anchor) or res_out == res_root or res_root.is_relative_to(res_out):
        raise RuntimeError(f"Refusing unsafe directory removal target: {res_out}")

    if sys.version_info >= (3, 12):
        def _onexc(func: Callable, path_str: str, _exc: BaseException) -> None:
            os.chmod(path_str, stat.S_IWRITE | stat.S_IREAD)
            func(path_str)

        shutil.rmtree(res_out, onexc=_onexc)
    else:
        def _onerror(func: Callable, path_str: str, _exc_info: tuple) -> None:
            os.chmod(path_str, stat.S_IWRITE | stat.S_IREAD)
            func(path_str)

        shutil.rmtree(res_out, onerror=_onerror)
    return True


def _parse_multi_arg(raw_items: list[str] | None) -> list[str]:
    if not raw_items:
        return []
    out: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            s = part.strip().strip("/\\").replace("\\", "/")
            if s:
                out.append(s)
    return out


def scan_repository(
    anchor_root: Path,
    out_dir: Path,
    self_path: Path,
    select_scopes: list[str],
    extra_excludes: list[str],
) -> tuple[list[FileRecord], list[BinaryRecord], list[str], IgnoredSummary]:
    automaton = IgnoreAutomaton(anchor_root, extra_excludes)
    res_out = out_dir.resolve()
    try:
        self_stat = self_path.stat()
        self_id: tuple[int, int] | None = (self_stat.st_dev, self_stat.st_ino)
    except OSError:
        self_id = None
    res_self = self_path.resolve()

    explicit_roots: set[str] = set()
    include_shallow_root = False
    if select_scopes:
        for sc in select_scopes:
            if sc in ("root", "."):
                include_shallow_root = True
            else:
                cand = anchor_root / sc
                if not cand.exists():
                    avail = sorted(
                        p.name for p in anchor_root.iterdir()
                        if p.is_dir() and p.name not in DEFAULT_IGNORE_DIRS and p.resolve() != res_out
                    )
                    raise SystemExit(
                        f"Selected scope '{sc}' not found under {anchor_root}. Available: root, {', '.join(avail)}"
                    )
                explicit_roots.add(sc)

    text_files: list[FileRecord] = []
    binaries: list[BinaryRecord] = []
    empty_dirs: list[str] = []
    ignored = IgnoredSummary()

    def _in_selected_scope(rel_posix: str, is_dir: bool) -> bool:
        if not select_scopes:
            return True
        if not is_dir and "/" not in rel_posix and include_shallow_root:
            return True
        for er in explicit_roots:
            if rel_posix == er or rel_posix.startswith(er + "/"):
                return True
            if is_dir and er.startswith(rel_posix + "/"):
                return True
        return False

    for cur_root, dirs, filenames in os.walk(anchor_root, topdown=True, followlinks=False):
        cur_path = Path(cur_root)
        automaton.load_dir_rules(cur_path)
        rel_cur = "." if cur_path == anchor_root else cur_path.relative_to(anchor_root).as_posix()

        kept_dirs: list[str] = []
        for dname in sorted(dirs):
            dpath = cur_path / dname
            if dpath.is_symlink():
                ignored.dir_count += 1
                continue
            if dpath.resolve() == res_out:
                continue
            d_rel = dname if rel_cur == "." else f"{rel_cur}/{dname}"
            if not _in_selected_scope(d_rel, is_dir=True):
                continue
            explicitly_named = d_rel in explicit_roots
            if not explicitly_named and (dname in DEFAULT_IGNORE_DIRS or automaton.is_ignored(dpath, is_dir=True)):
                ignored.dir_count += 1
                continue
            kept_dirs.append(dname)
        dirs[:] = kept_dirs

        kept_any_entry = bool(kept_dirs)
        for fname in sorted(filenames):
            fpath = cur_path / fname
            if fpath.is_symlink():
                ignored.file_count += 1
                continue
            try:
                fstat = fpath.stat()
            except OSError:
                continue
            if fpath.resolve() == res_self or (self_id is not None and self_id[1] != 0 and (fstat.st_dev, fstat.st_ino) == self_id):
                continue
            f_rel = fname if rel_cur == "." else f"{rel_cur}/{fname}"
            if not _in_selected_scope(f_rel, is_dir=False):
                continue
            if f_rel not in explicit_roots and automaton.is_ignored(fpath, is_dir=False):
                ignored.file_count += 1
                ignored.byte_total += fstat.st_size
                continue

            kept_any_entry = True
            classified = classify_and_load_file(fpath, f_rel, rel_cur)
            if isinstance(classified, FileRecord):
                classified.idx = len(text_files)
                text_files.append(classified)
            else:
                binaries.append(classified)

        if rel_cur != "." and not kept_any_entry:
            if not select_scopes or any(rel_cur == er or rel_cur.startswith(er + "/") for er in explicit_roots):
                empty_dirs.append(rel_cur)

    return text_files, binaries, empty_dirs, ignored


def partition_repository(
    text_files: list[FileRecord],
    edges: dict[tuple[int, int], float],
    select_scopes: list[str],
    compact_scopes: set[str],
    no_split: bool,
    max_files: int,
    min_files: int,
    max_depth: int,
    gamma: float,
    ext: str,
) -> list[BundleSpec]:
    if not text_files:
        return [BundleSpec(index=1, slug="topology_ledger", filename=f"01_topology_ledger.{ext}", scope_lca=".", file_indices=[])]

    raw_domains: list[tuple[str, list[int]]] = []
    if select_scopes:
        explicit_dirs = [s for s in select_scopes if s not in ("root", ".")]
        if any(s in ("root", ".") for s in select_scopes):
            r_idxs = [f.idx for f in text_files if "/" not in f.rel_posix]
            if r_idxs:
                raw_domains.append(("__ROOT__", r_idxs))
        assigned: set[int] = {i for _, grp in raw_domains for i in grp}
        for sc in sorted(explicit_dirs, key=lambda x: (-len(x), x)):
            grp = [
                f.idx for f in text_files
                if f.idx not in assigned and (f.rel_posix == sc or f.rel_posix.startswith(sc + "/"))
            ]
            if grp:
                assigned.update(grp)
                raw_domains.append((sc, sorted(grp)))
    else:
        has_subdirs = any("/" in f.rel_posix for f in text_files)
        if not has_subdirs:
            raw_domains.append((".", [f.idx for f in text_files]))
        else:
            root_idxs = [f.idx for f in text_files if "/" not in f.rel_posix]
            if root_idxs:
                raw_domains.append(("__ROOT__", root_idxs))
            by_top: dict[str, list[int]] = {}
            for f in text_files:
                if "/" in f.rel_posix:
                    top = f.rel_posix.split("/", 1)[0]
                    by_top.setdefault(top, []).append(f.idx)
            for top in sorted(by_top.keys()):
                raw_domains.append((top, sorted(by_top[top])))

    domains = merge_excess_domains(raw_domains, text_files, edges, max_files)
    m = len(domains)
    k_per_domain_max = max(1, max_files - m + 1)

    domain_tables: list[dict[int, DomainCandidate]] = []
    for dom_name, dom_idxs in domains:
        if "+" in dom_name:
            w_sum = float(sum(text_files[i].active_tokens for i in dom_idxs))
            domain_tables.append({
                1: DomainCandidate(k=1, phi_max=w_sum, phi_reg=0.45 * w_sum, shards=[dom_idxs])
            })
        else:
            tree = build_domain_tree(dom_name, dom_idxs, text_files, edges, compact_scopes, no_split)
            tbl = solve_domain_dp(
                root=tree,
                files=text_files,
                edges=edges,
                k_limit=k_per_domain_max,
                min_files=min_files,
                max_depth=max_depth,
                gamma=gamma,
            )
            domain_tables.append(tbl)

    chosen_candidates = solve_master_allocation(domain_tables, max_files=max_files)

    ordered_shards: list[tuple[str, list[int]]] = []
    for (dom_name, _), cand in zip(domains, chosen_candidates):
        shards_sorted = sorted(
            cand.shards,
            key=lambda s: (_lca_posix([text_files[i].rel_posix for i in s]), text_files[s[0]].rel_posix),
        )
        for sh in shards_sorted:
            lca = "root" if dom_name == "__ROOT__" else _lca_posix([text_files[i].rel_posix for i in sh])
            ordered_shards.append((lca, sh))

    ordered_shards.sort(key=lambda item: (0 if item[0] == "root" else 1, item[0]))

    used_slugs: dict[str, int] = {}
    specs: list[BundleSpec] = []
    for idx, (lca, sh) in enumerate(ordered_shards, start=1):
        base_slug = "root" if lca in ("root", ".") else _slugify(lca)
        cnt = used_slugs.get(base_slug, 0) + 1
        used_slugs[base_slug] = cnt
        slug = base_slug if cnt == 1 else f"{base_slug}_p{cnt}"
        scope_display = "." if lca == "root" else lca
        specs.append(
            BundleSpec(
                index=idx,
                slug=slug,
                filename=f"{idx:02d}_{slug}.{ext}",
                scope_lca=scope_display,
                file_indices=sh,
            )
        )
    return specs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pack_context.py",
        description="Zero-residue polyglot AST & Tree-DP repository serializer for Gemini ingestion.",
    )
    p.add_argument("target", nargs="?", default=None, help="Target project directory (default: script directory).")
    p.add_argument("--clean", action="store_true", help="Remove ./Conducted_context and exit.")
    p.add_argument("--out", default=None, help="Output directory (default: <target>/Conducted_context).")
    p.add_argument("--select", nargs="+", default=None, help="Specific subfolders or 'root' to serialize.")
    p.add_argument("--compact", nargs="+", default=None, help="Subfolders to lock into single unsplit bundles.")
    p.add_argument("--no-split", action="store_true", help="Disable subfolder bifurcation globally.")
    p.add_argument("--exclude", nargs="+", default=None, help="Additional gitignore-style exclusion patterns.")
    p.add_argument("--max-files", type=int, default=10, help="Maximum output bundle count K_max (default: 10).")
    p.add_argument("--max-tokens", type=int, default=900000, help="Global BPE token ceiling (default: 900000).")
    p.add_argument("--full", action="store_true", help="Force verbatim payload for all text files regardless of token ceiling.")
    p.add_argument("--max-depth", type=int, default=6, help="Maximum directory split recursion depth (default: 6).")
    p.add_argument("--min-files", type=int, default=2, help="Minimum files per bifurcated shard (default: 2).")
    p.add_argument("--gamma", type=float, default=1.25, help="Depth-cut damping factor > 1.0 (default: 1.25).")
    p.add_argument("--ext", choices=("md", "txt"), default="md", help="Output bundle file extension (default: md).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.max_files < 1:
        raise SystemExit("--max-files must be >= 1.")

    self_path = Path(__file__).resolve()
    anchor_root = Path(args.target).resolve() if args.target else self_path.parent
    if not anchor_root.is_dir():
        raise SystemExit(f"Target directory does not exist: {anchor_root}")

    out_dir = Path(args.out).resolve() if args.out else (anchor_root / DEFAULT_OUT_NAME)

    if args.clean:
        removed = safe_remove_output_dir(out_dir, anchor_root)
        status = "Removed" if removed else "Clean (already absent)"
        print(f"{status}: {out_dir}")
        return 0

    select_scopes = _parse_multi_arg(args.select)
    compact_scopes = set(_parse_multi_arg(args.compact))
    extra_excludes = _parse_multi_arg(args.exclude)

    text_files, binaries, empty_dirs, ignored = scan_repository(
        anchor_root=anchor_root,
        out_dir=out_dir,
        self_path=self_path,
        select_scopes=select_scopes,
        extra_excludes=extra_excludes,
    )

    populate_contracts(text_files)
    edges = build_reference_graph(text_files)
    compute_katz_and_budget(
        files=text_files,
        edges=edges,
        max_tokens=args.max_tokens,
        force_full=args.full,
    )

    bundles = partition_repository(
        text_files=text_files,
        edges=edges,
        select_scopes=select_scopes,
        compact_scopes=compact_scopes,
        no_split=args.no_split,
        max_files=args.max_files,
        min_files=args.min_files,
        max_depth=args.max_depth,
        gamma=args.gamma,
        ext=args.ext,
    )

    rendered = synthesize_bundles(
        anchor_root=anchor_root,
        bundles=bundles,
        files=text_files,
        binaries=binaries,
        empty_dirs=empty_dirs,
        ignored=ignored,
        edges=edges,
    )

    verify_bundles_in_ram(rendered, text_files)

    safe_remove_output_dir(out_dir, anchor_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in sorted(rendered.items()):
        (out_dir / fname).write_bytes(content.encode("utf-8"))

    tot_tokens = sum(f.active_tokens for f in text_files)
    print(f"Materialized {len(rendered)} bundle(s) -> {out_dir}")
    print(f"Text: {len(text_files)} files (~{tot_tokens} tokens) | Binary: {len(binaries)} | Verification: PASS")
    for b in bundles:
        b_tok = sum(text_files[i].active_tokens for i in b.file_indices)
        print(f"  {b.filename:<36} files={len(b.file_indices):<4} tokens=~{b_tok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())