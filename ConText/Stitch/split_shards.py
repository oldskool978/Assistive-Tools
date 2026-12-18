#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_SOFT_LINE_LIMIT = 1000
DEFAULT_HARD_LINE_LIMIT = 1500

BANNER_RULE_RE = re.compile(
    r"^[ \t]*(?://|#|/\*|\*|--|<!--)[ \t]*[=\-*~_#+]{4,}[ \t]*(?:\*/|-->)?[ \t]*$"
)
SUGGEST_HTML_TAG_RE = re.compile(r"^[ \t]*(?:</head>|</style>|</script>|<script\b|<body\b)", re.IGNORECASE)
SUGGEST_SECTION_RE = re.compile(r"^[ \t]*(?://|<!--|/\*|#)[ \t]*([A-Z][A-Z0-9 /&+(),\-]{4,})[ \t]*(?:-->|\*/)?[ \t]*$")
SUGGEST_TOP_DECL_RE = re.compile(r"^(?:function|async function|class|def|async def)\s+[A-Za-z_][A-Za-z0-9_]*")


class SplitError(RuntimeError):
    pass


@dataclass(frozen=True)
class CutSpec:
    mode: str
    value: str
    occurrence: Optional[int] = None
    snap_banner: bool = True
    label: str = ""


@dataclass(frozen=True)
class ResolvedCut:
    offset: int
    line_no: int
    spec: CutSpec
    matched_line: int
    brace_depth: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_source(raw: bytes, label: str) -> bytes:
    if b"\x00" in raw:
        raise SplitError(f"Binary NUL byte rejected: {label}")
    body = raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    try:
        body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SplitError(f"Invalid UTF-8 in {label}: {exc}") from exc
    return body.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def compute_line_starts(text: str) -> List[int]:
    starts = [0]
    pos = 0
    while True:
        nl = text.find("\n", pos)
        if nl == -1:
            break
        starts.append(nl + 1)
        pos = nl + 1
    return starts


def offset_to_line(line_starts: Sequence[int], offset: int) -> int:
    lo, hi = 0, len(line_starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if line_starts[mid] <= offset:
            lo = mid + 1
        else:
            hi = mid - 1
    return max(1, hi + 1)


def parse_inline_occurrence(raw: str) -> Tuple[str, Optional[int]]:
    m = re.match(r"^@(\d+):(.*)$", raw, flags=re.DOTALL)
    if m:
        occ = int(m.group(1))
        if occ < 1:
            raise SplitError(f"Occurrence index must be >= 1, got {occ}")
        return m.group(2), occ
    return raw, None


def compute_brace_depths_per_line(text: str, ext: str) -> List[int]:
    lines = text.splitlines(keepends=True)
    depths: List[int] = [0] * (len(lines) + 1)
    is_html = ext.lower() in {".html", ".htm"}
    in_code = not is_html
    depth = 0
    in_block_comment = False
    in_quote: Optional[str] = None
    in_template = False

    for idx, line in enumerate(lines):
        depths[idx] = depth
        if is_html:
            low = line.lower()
            if not in_code:
                if "<script" in low or "<style" in low:
                    if "</script>" not in low and "</style>" not in low:
                        in_code = True
                        depth = 0
                continue
            if "</script>" in low or "</style>" in low:
                in_code = False
                depth = 0
                in_block_comment = False
                in_quote = None
                in_template = False
                continue

        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue
            if in_quote is not None:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_quote:
                    in_quote = None
                i += 1
                continue
            if in_template:
                if ch == "\\":
                    i += 2
                    continue
                if ch == "`":
                    in_template = False
                i += 1
                continue
            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch in ("'", '"'):
                in_quote = ch
                i += 1
                continue
            if ch == "`":
                in_template = True
                i += 1
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            i += 1

    depths[len(lines)] = depth
    return depths


def snap_up_over_banner(lines: Sequence[str], line_idx: int) -> int:
    cur = line_idx
    while cur > 0 and BANNER_RULE_RE.match(lines[cur - 1]):
        cur -= 1
    return cur


def resolve_cut(
    text: str,
    lines: Sequence[str],
    line_starts: Sequence[int],
    brace_depths: Sequence[int],
    spec: CutSpec,
) -> ResolvedCut:
    total_lines = len(lines)

    if spec.mode in ("after_line", "before_line"):
        try:
            ln = int(spec.value)
        except ValueError as exc:
            raise SplitError(f"Invalid line number {spec.value!r}") from exc
        if ln < 1 or ln > total_lines:
            raise SplitError(f"Line {ln} out of range (1..{total_lines})")
        if spec.mode == "before_line":
            target_idx = snap_up_over_banner(lines, ln - 1) if spec.snap_banner else (ln - 1)
            offset = line_starts[target_idx]
        else:
            target_idx = ln
            offset = line_starts[target_idx] if target_idx < len(line_starts) else len(text)
        line_no = offset_to_line(line_starts, offset) if offset < len(text) else total_lines + 1
        bd = brace_depths[min(line_no - 1, len(brace_depths) - 1)]
        return ResolvedCut(offset=offset, line_no=line_no, spec=spec, matched_line=ln, brace_depth=bd)

    matches: List[Tuple[int, int]] = []
    if spec.mode in ("after", "before"):
        needle = spec.value.replace("\r\n", "\n").replace("\r", "\n")
        if not needle:
            raise SplitError("Empty anchor string rejected.")
        start = 0
        while True:
            pos = text.find(needle, start)
            if pos == -1:
                break
            matches.append((pos, pos + len(needle)))
            start = pos + 1
    elif spec.mode in ("regex_after", "regex_before"):
        try:
            rx = re.compile(spec.value, flags=re.MULTILINE)
        except re.error as exc:
            raise SplitError(f"Invalid regex {spec.value!r}: {exc}") from exc
        for m in rx.finditer(text):
            matches.append((m.start(), m.end()))
    else:
        raise SplitError(f"Unknown cut mode: {spec.mode}")

    if not matches:
        raise SplitError(f"Anchor not found ({spec.mode}): {spec.value!r}")

    if spec.occurrence is not None:
        if spec.occurrence > len(matches):
            raise SplitError(
                f"Anchor ({spec.mode}) {spec.value!r} matched {len(matches)} time(s), "
                f"cannot select occurrence #{spec.occurrence}."
            )
        m_start, m_end = matches[spec.occurrence - 1]
    elif len(matches) > 1:
        hit_lines = ", ".join(f"L{offset_to_line(line_starts, s)}" for s, _ in matches[:8])
        more = f" (+{len(matches) - 8} more)" if len(matches) > 8 else ""
        raise SplitError(
            f"Ambiguous anchor ({spec.mode}) {spec.value!r}: matched {len(matches)} times "
            f"at {hit_lines}{more}. Prefix with '@N:' or use a longer quote."
        )
    else:
        m_start, m_end = matches[0]

    matched_line = offset_to_line(line_starts, m_start)

    if spec.mode in ("before", "regex_before"):
        nl = text.rfind("\n", 0, m_start)
        col0_offset = (nl + 1) if nl != -1 else 0
        line_idx = offset_to_line(line_starts, col0_offset) - 1
        if spec.snap_banner:
            line_idx = snap_up_over_banner(lines, line_idx)
        offset = line_starts[line_idx]
    else:
        if m_end > 0 and text[m_end - 1] == "\n":
            offset = m_end
        else:
            nl = text.find("\n", m_end)
            offset = (nl + 1) if nl != -1 else len(text)

    if offset <= 0 or offset >= len(text):
        raise SplitError(
            f"Cut for {spec.value!r} resolved to file boundary (offset={offset}); "
            f"would create an empty shard."
        )
    if text[offset - 1] != "\n":
        raise SplitError(f"Column-0 invariant violated at offset {offset}.")

    line_no = offset_to_line(line_starts, offset)
    bd = brace_depths[min(line_no - 1, len(brace_depths) - 1)]
    return ResolvedCut(offset=offset, line_no=line_no, spec=spec, matched_line=matched_line, brace_depth=bd)


def inspect_shard_indent(chunk: str) -> Tuple[int, str, str]:
    lines = chunk.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return 0, "", ""
    min_indent = min(len(ln) - len(ln.lstrip(" \t")) for ln in non_empty)
    head = non_empty[0].strip()[:58]
    tail = non_empty[-1].strip()[:58]
    return min_indent, head, tail


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".split_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_plan_file(plan_path: Path) -> Tuple[Optional[str], List[CutSpec]]:
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    target = data.get("target")
    raw_cuts = data.get("cuts")
    if not isinstance(raw_cuts, list) or not raw_cuts:
        raise SplitError(f"Plan file {plan_path} must define a non-empty 'cuts' array.")
    specs: List[CutSpec] = []
    for item in raw_cuts:
        if not isinstance(item, dict):
            raise SplitError("Each cut entry in plan JSON must be an object.")
        mode = str(item.get("mode", "")).strip()
        value = str(item.get("value", ""))
        occ = item.get("occurrence")
        if occ is not None:
            occ = int(occ)
        snap = bool(item.get("snap_banner", True))
        label = str(item.get("label", ""))
        specs.append(CutSpec(mode=mode, value=value, occurrence=occ, snap_banner=snap, label=label))
    return target, specs


def emit_plan_file(plan_path: Path, target_rel: str, specs: Sequence[CutSpec]) -> None:
    payload = {
        "target": target_rel,
        "cuts": [
            {
                "mode": s.mode,
                "value": s.value,
                **({"occurrence": s.occurrence} if s.occurrence is not None else {}),
                "snap_banner": s.snap_banner,
                **({"label": s.label} if s.label else {}),
            }
            for s in specs
        ],
    }
    atomic_write_bytes(plan_path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def suggest_boundaries(target: Path, text: str) -> int:
    lines = text.splitlines()
    brace_depths = compute_brace_depths_per_line(text, target.suffix)
    print(f"Structural boundary candidates for {target} ({len(lines)} lines):")
    print(f"{'LINE':>6}  {'DEPTH':>5}  {'MODE':<8}  {'ANCHOR QUOTE'}")
    print("-" * 88)
    seen_lines = set()
    for idx, line in enumerate(lines):
        ln = idx + 1
        bd = brace_depths[idx]
        if SUGGEST_HTML_TAG_RE.match(line):
            stripped = line.strip()
            mode = "after" if stripped.startswith("</") else "before"
            if ln not in seen_lines:
                seen_lines.add(ln)
                print(f"{ln:>6}  {bd:>5}  {mode:<8}  {stripped[:64]!r}")
            continue
        m_sec = SUGGEST_SECTION_RE.match(line)
        if m_sec and bd == 0:
            if ln not in seen_lines:
                seen_lines.add(ln)
                print(f"{ln:>6}  {bd:>5}  {'before':<8}  {line.strip()[:64]!r}")
            continue
        if bd == 0 and SUGGEST_TOP_DECL_RE.match(line):
            if ln not in seen_lines:
                seen_lines.add(ln)
                print(f"{ln:>6}  {bd:>5}  {'before':<8}  {line.strip()[:64]!r}")
    return 0


class OrderedCutAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        items = getattr(namespace, "cli_cuts", None)
        if items is None:
            items = []
            setattr(namespace, "cli_cuts", items)
        items.append((self.dest, values))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="split_shards.py",
        description="Deterministic column-0 boundary file splitter for stitch.py.",
    )
    p.add_argument("target", nargs="?", type=Path, help="Source monolith file to split.")
    p.add_argument("--plan", type=Path, default=None, help="Load cut plan from JSON file.")
    p.add_argument("--emit-plan", type=Path, default=None, help="Write resolved cut plan JSON to path.")
    p.add_argument("--after", dest="after", action=OrderedCutAction, help="Cut on line after exact quote (prefix @N: for Nth match).")
    p.add_argument("--before", dest="before", action=OrderedCutAction, help="Cut at col-0 before exact quote (snaps over divider banners).")
    p.add_argument("--regex-after", dest="regex_after", action=OrderedCutAction, help="Cut on line after regex match.")
    p.add_argument("--regex-before", dest="regex_before", action=OrderedCutAction, help="Cut at col-0 before regex match.")
    p.add_argument("--after-line", dest="after_line", action=OrderedCutAction, help="Cut after 1-based line number.")
    p.add_argument("--before-line", dest="before_line", action=OrderedCutAction, help="Cut before 1-based line number.")
    p.add_argument("--no-snap-banner", action="store_true", help="Disable automatic comment-divider banner snapping for --before.")
    p.add_argument("--suggest", action="store_true", help="Discover and print natural column-0 seam candidates.")
    p.add_argument("--dry-run", action="store_true", help="Validate anchors, parity, and line budgets without writing shards.")
    p.add_argument("--force", action="store_true", help="Overwrite existing .partN.* files for this target.")
    p.add_argument("--soft-limit", type=int, default=DEFAULT_SOFT_LINE_LIMIT, help="Soft line limit check (default: 1000).")
    p.add_argument("--hard-limit", type=int, default=DEFAULT_HARD_LINE_LIMIT, help="Hard line ceiling check (default: 1500).")
    p.add_argument("--allow-overflow", action="store_true", help="Permit shards exceeding hard ceiling.")
    p.add_argument("--park", action="store_true", help="Invoke stitch.py park --force on target after writing shards.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    specs: List[CutSpec] = []
    plan_target: Optional[str] = None
    if args.plan is not None:
        plan_target, specs = load_plan_file(args.plan)

    target_path = args.target if args.target is not None else (Path(plan_target) if plan_target else None)
    if target_path is None:
        parser.error("Provide a target file path or --plan with 'target'.")
    if not target_path.is_file():
        raise SplitError(f"Target file not found: {target_path}")

    raw_bytes = target_path.read_bytes()
    norm_bytes = normalize_source(raw_bytes, str(target_path))
    text = norm_bytes.decode("utf-8")

    if args.suggest:
        return suggest_boundaries(target_path, text)

    for mode, raw_val in getattr(args, "cli_cuts", None) or []:
        if mode in ("after_line", "before_line"):
            specs.append(CutSpec(mode=mode, value=str(raw_val), snap_banner=not args.no_snap_banner))
        else:
            val, occ = parse_inline_occurrence(str(raw_val))
            specs.append(CutSpec(mode=mode, value=val, occurrence=occ, snap_banner=not args.no_snap_banner))

    if not specs:
        raise SplitError("No cut anchors supplied. Use --after/--before, --plan, or --suggest.")

    lines = text.splitlines(keepends=True)
    line_starts = compute_line_starts(text)
    brace_depths = compute_brace_depths_per_line(text, target_path.suffix)

    resolved: List[ResolvedCut] = [
        resolve_cut(text, lines, line_starts, brace_depths, spec) for spec in specs
    ]
    resolved.sort(key=lambda r: r.offset)

    for prev, curr in zip(resolved, resolved[1:]):
        if prev.offset == curr.offset:
            raise SplitError(
                f"Duplicate cut boundary at L{curr.line_no}: "
                f"{prev.spec.value!r} and {curr.spec.value!r}"
            )

    boundaries = [0] + [r.offset for r in resolved] + [len(text)]
    shard_texts = [text[a:b] for a, b in zip(boundaries, boundaries[1:])]
    shard_bytes = [s.encode("utf-8") for s in shard_texts]

    stitched_check = b"".join(shard_bytes)
    src_sha = sha256_bytes(norm_bytes)
    chk_sha = sha256_bytes(stitched_check)
    if stitched_check != norm_bytes or src_sha != chk_sha:
        raise SplitError(f"Lossless conservation failure (src={src_sha[:12]}, concat={chk_sha[:12]}).")

    stem = target_path.stem
    ext = target_path.suffix
    parent = target_path.parent
    shard_paths = [parent / f"{stem}.part{i}{ext}" for i in range(1, len(shard_bytes) + 1)]

    if args.emit_plan is not None:
        ordered_specs = [r.spec for r in resolved]
        emit_plan_file(args.emit_plan, target_path.as_posix(), ordered_specs)
        print(f"Wrote plan: {args.emit_plan}")

    print(f"SPLIT PLAN // {target_path} ({len(lines)} lines, sha256={src_sha[:12]})")
    print(f"{'SHARD':<24} {'SPAN':<13} {'LINES':>5} {'IND':>4} {'CUT_BD':>6}  {'HEAD (COL-0 START)'}")
    print("-" * 100)

    budget_errors: List[str] = []
    warnings: List[str] = []
    cur_line = 1
    for idx, (spath, stext, sbytes) in enumerate(zip(shard_paths, shard_texts, shard_bytes)):
        ln_cnt = len(sbytes.splitlines())
        end_line = cur_line + ln_cnt - 1
        min_ind, head, _ = inspect_shard_indent(stext)
        cut_bd = resolved[idx - 1].brace_depth if idx > 0 else 0
        bd_flag = f"{cut_bd}" if cut_bd == 0 else f"!{cut_bd}"

        status = ""
        if ln_cnt == 0:
            budget_errors.append(f"{spath.name}: empty shard")
            status = " [EMPTY]"
        elif ln_cnt > args.hard_limit:
            msg = f"{spath.name}: {ln_cnt} lines exceeds hard ceiling ({args.hard_limit})"
            if not args.allow_overflow:
                budget_errors.append(msg)
            else:
                warnings.append(f"OVERRIDE: {msg}")
            status = " [OVER_HARD]"
        elif ln_cnt > args.soft_limit:
            warnings.append(f"SOFT_WARN: {spath.name}: {ln_cnt} lines exceeds soft limit ({args.soft_limit})")
            status = " [SOFT_WARN]"

        if cut_bd > 0:
            warnings.append(f"SCOPE_WARN: {spath.name} starts at brace depth {cut_bd} (L{cur_line})")

        span_str = f"L{cur_line}..L{end_line}"
        print(f"{spath.name:<24} {span_str:<13} {ln_cnt:>5} {min_ind:>3}s {bd_flag:>6}  {head}{status}")
        cur_line = end_line + 1

    print("-" * 100)
    print(f"Conservation: EXACT (sha256={chk_sha[:12]}) | Column-0 tails: VERIFIED ({len(shard_paths)} shards)")
    for w in warnings:
        print(f"WARN: {w}", file=sys.stderr)

    if budget_errors:
        for e in budget_errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("Dry-run complete; no files written.")
        return 0

    existing_parts = sorted(
        p for p in parent.glob(f"{stem}.part*{ext}")
        if re.match(rf"^{re.escape(stem)}\.part[1-9][0-9]*{re.escape(ext)}$", p.name)
    )
    if existing_parts and not args.force:
        names = ", ".join(p.name for p in existing_parts[:6])
        raise SplitError(f"Existing shard(s) found ({names}). Pass --force to replace.")

    for old_p in existing_parts:
        if old_p not in shard_paths:
            old_p.unlink()

    for spath, sbytes in zip(shard_paths, shard_bytes):
        atomic_write_bytes(spath, sbytes)

    print(f"Emitted {len(shard_paths)} column-0 shards.")

    if args.park:
        stitch_py = Path(__file__).resolve().parent / "stitch.py"
        if not stitch_py.is_file():
            raise SplitError(f"stitch.py not found next to splitter at {stitch_py}")
        cmd = [sys.executable, str(stitch_py), "park", target_path.as_posix(), "--force"]
        if args.allow_overflow:
            cmd.append("--allow-overflow")
        res = subprocess.run(cmd, check=False)
        return res.returncode

    print(f"Next: python stitch.py park {target_path.as_posix()} --force")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SplitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)