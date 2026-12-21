"""SHA-256 spec lock for Track 6 proved kernels (`kernels/` and `kernels_worker/`).

`kernels/` locks every `.rt` / `.antt` file. `kernels_worker/` locks the
byte-identical specs/proofs plus the extracted proved kernel definitions
from `main.rt` (the unverified worker driver is intentionally excluded).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KERNELS = ROOT / "kernels"
WORKER = ROOT / "kernels_worker"
KERNELS_LOCK = KERNELS / "spec_lock.sha256"
WORKER_LOCK = WORKER / "spec_lock.sha256"

ANTT_REL = [
    "proofs/Invariants.antt",
    "proofs/Lib.antt",
    "proofs/PredTileAvx2.antt",
    "proofs/PredTileAvx512.antt",
    "specs/Lib.antt",
]

# Proved per-tile kernels shared by kernels/ and kernels_worker/. `main` is
# the tiny self-check (kernels/) or the unverified worker driver (kernels_worker/).
PROVED_KERNEL_FNS = (
    "pred_byte_ref",
    "avx512_pred_tile",
    "avx2_pred_tile",
    "fused_row_matches",
    "fused_row_project",
    "compact_mask_byte",
    "fused_scalar_i64",
    "fused_avx2_i64",
    "fused_avx512_i64",
    "fused_dispatch_i64",
)

_FN_START = re.compile(r"^(?:asm\s+)?fn\s+(\w+)\b")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _crate_sources(crate: Path) -> list[Path]:
    return sorted(p for p in crate.rglob("*") if p.suffix in {".rt", ".antt"} and p.is_file())


def lock_text_for_files(crate: Path, files: list[Path]) -> str:
    lines: list[str] = []
    h_all = hashlib.sha256()
    for p in files:
        data = p.read_bytes()
        d = sha256_bytes(data)
        rel = p.relative_to(crate).as_posix()
        lines.append(f"{d}  {rel}")
        h_all.update(rel.encode())
        h_all.update(b"\0")
        h_all.update(data)
    lines.append(f"{h_all.hexdigest()}  *AGGREGATE*")
    return "\n".join(lines) + "\n"


def kernels_lock_text() -> str:
    return lock_text_for_files(KERNELS, _crate_sources(KERNELS))


def _leading_header_start(lines: list[str], fn_line: int) -> int:
    j = fn_line
    while j > 0:
        prev = lines[j - 1].lstrip()
        if (
            prev.startswith("#[")
            or prev.startswith("///")
            or prev.startswith("//")
            or prev.strip() == ""
        ):
            j -= 1
            continue
        break
    return j


def _span_to_matching_brace(text: str, open_at: int) -> int:
    if open_at >= len(text) or text[open_at] != "{":
        raise ValueError("expected '{{' at body start")
    depth = 0
    i = open_at
    n = len(text)
    in_str = False
    str_ch = ""
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == str_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_ch = ch
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced braces while extracting proved kernel")


def _skip_ws_and_comments(src: str, i: int) -> int:
    n = len(src)
    while i < n:
        if src[i] in " \t\r\n":
            i += 1
            continue
        if src.startswith("//", i):
            nl = src.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        break
    return i


def _skip_paren_group(src: str, i: int) -> int:
    if src[i] != "(":
        raise ValueError("expected '('")
    depth = 0
    n = len(src)
    while i < n:
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced parentheses")


def _find_fn_body_open(src: str, fn_pos: int) -> int:
    """Skip signature + requires/ensures contracts; return index of the body '{'."""
    i = src.find("(", fn_pos)
    if i < 0:
        raise ValueError("no parameter list")
    i = _skip_paren_group(src, i)
    i = _skip_ws_and_comments(src, i)
    if src.startswith("->", i):
        i += 2
        while i < len(src):
            i = _skip_ws_and_comments(src, i)
            if src.startswith("requires", i) or src.startswith("ensures", i) or src.startswith("for", i) or (
                i < len(src) and src[i] == "{"
            ):
                break
            i += 1
    while i < len(src):
        i = _skip_ws_and_comments(src, i)
        if src.startswith("requires", i) or src.startswith("ensures", i):
            brace = src.find("{", i)
            i = _span_to_matching_brace(src, brace)
            continue
        if src.startswith("for", i) and (i + 3 == len(src) or not (src[i + 3].isalnum() or src[i + 3] == "_")):
            i += 3
            i = _skip_ws_and_comments(src, i)
            if i < len(src) and src[i] in "\"'":
                q = src[i]
                i += 1
                while i < len(src) and src[i] != q:
                    if src[i] == "\\":
                        i += 2
                        continue
                    i += 1
                i += 1
            i = _skip_ws_and_comments(src, i)
            if i < len(src) and src[i] == "{":
                return i
            continue
        if i < len(src) and src[i] == "{":
            return i
        raise ValueError(f"could not find function body near {fn_pos}")
    raise ValueError("could not find function body")


def extract_proved_kernels(src: str) -> dict[str, str]:
    """Return {fn_name: full definition including attributes} for proved kernels."""
    lines = src.splitlines(keepends=True)
    found: dict[str, tuple[int, int]] = {}
    offset = 0
    line_offsets: list[int] = []
    for line in lines:
        line_offsets.append(offset)
        offset += len(line)

    for i, line in enumerate(lines):
        m = _FN_START.match(line.lstrip())
        if not m:
            continue
        name = m.group(1)
        if name not in PROVED_KERNEL_FNS:
            continue
        start_line = _leading_header_start(lines, i)
        start = line_offsets[start_line]
        fn_pos = line_offsets[i] + line.index("fn ")
        brace = _find_fn_body_open(src, fn_pos)
        end = _span_to_matching_brace(src, brace)
        found[name] = (start, end)

    missing = [n for n in PROVED_KERNEL_FNS if n not in found]
    if missing:
        raise ValueError(f"missing proved kernels: {missing}")
    return {name: src[found[name][0] : found[name][1]] for name in PROVED_KERNEL_FNS}


def worker_lock_entries() -> list[tuple[str, bytes]]:
    entries: list[tuple[str, bytes]] = []
    for rel in ANTT_REL:
        entries.append((rel, (WORKER / rel).read_bytes()))
    src = (WORKER / "main.rt").read_text()
    kernels = extract_proved_kernels(src)
    for name in PROVED_KERNEL_FNS:
        entries.append((f"main.rt#{name}", kernels[name].encode()))
    return entries


def worker_lock_text() -> str:
    lines: list[str] = []
    h_all = hashlib.sha256()
    for rel, data in worker_lock_entries():
        d = sha256_bytes(data)
        lines.append(f"{d}  {rel}")
        h_all.update(rel.encode())
        h_all.update(b"\0")
        h_all.update(data)
    lines.append(f"{h_all.hexdigest()}  *AGGREGATE*")
    return "\n".join(lines) + "\n"


def write_locks() -> tuple[str, str]:
    k = kernels_lock_text()
    KERNELS_LOCK.write_text(k)
    w = worker_lock_text()
    WORKER_LOCK.write_text(w)
    return k, w


def antt_mismatches() -> list[str]:
    bad: list[str] = []
    for rel in ANTT_REL:
        left = KERNELS / rel
        right = WORKER / rel
        if not left.is_file() or not right.is_file():
            bad.append(f"missing {rel}")
            continue
        if left.read_bytes() != right.read_bytes():
            bad.append(rel)
    return bad


def proved_kernel_mismatches(kernels_src: str | None = None, worker_src: str | None = None) -> list[str]:
    k = extract_proved_kernels(kernels_src if kernels_src is not None else (KERNELS / "main.rt").read_text())
    w = extract_proved_kernels(worker_src if worker_src is not None else (WORKER / "main.rt").read_text())
    return [name for name in PROVED_KERNEL_FNS if k[name] != w[name]]
