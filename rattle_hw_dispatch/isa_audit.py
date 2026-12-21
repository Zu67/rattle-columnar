"""objdump ISA-gating audit for per-TU C kernels and Rattle AVX2 sources.

Used by tests/test_isa_objdump.py and verify_hw_dispatch.py. Never guesses:
every finding is parsed from `objdump -d` of a real binary or from .rt text.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCALAR_SYMBOLS = (
    "hw_scalar_ref",
    "hw_scalar_bounds_checked",
    "hw_scalar_bounds_checked_n",
    "hw_scalar_bounds_elim",
    "hw_branchless",
    "hw_fused_unroll2",
    "hw_fused_unroll4",
    "hw_aligned_tiled",
    "hw_unaligned_untiled",
    "hw_kernel_lookup",
    "hw_kernel_supported",
    "hw_kernel_names",
)

AVX2_SYMBOLS = ("hw_avx2",)
AVX512F_SYMBOLS = ("hw_avx512f",)

# AVX-512BW / DQ / VL mnemonics that must not appear in an avx512f-only body.
AVX512F_FORBIDDEN_MNEMONICS = (
    "kmovb",
    "kmovd",
    "kmovq",
    "kandb",
    "kandd",
    "kandq",
    "kortb",
    "kord",
    "korq",
    "kxnorb",
    "kxnord",
    "kxnorq",
    "kxorb",
    "kxord",
    "kxorq",
    "knotb",
    "knotd",
    "knotq",
    "kmovb",
)

AVX2_FORBIDDEN_RATTLE = (
    "vmovdqu64",
    "vpandq",
    "kandq",
    "kmovq",
    "kmovb",
    "kmovd",
    "zmm",
)

LEGACY_PREFIXES = {
    0xF0, 0xF2, 0xF3, 0x2E, 0x36, 0x3E, 0x26, 0x64, 0x65, 0x66, 0x67,
}

SYM_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
HEX_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s*((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$"
)
KREG_RE = re.compile(r"(?:^|[^a-z0-9_])%?k[0-7](?:$|[^a-z0-9_])")
ZMM_RE = re.compile(r"%?zmm[0-9]+", re.I)
YMM_RE = re.compile(r"%?ymm[0-9]+", re.I)


@dataclass
class SymbolDump:
    name: str
    lines: list[str] = field(default_factory=list)
    bytes_: bytes = b""
    text: str = ""


def objdump_disassemble(path: Path | str) -> str:
    cmd = ["objdump", "-d", "-w", str(path)]
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)


def parse_symbols(dump: str) -> dict[str, SymbolDump]:
    symbols: dict[str, SymbolDump] = {}
    current: SymbolDump | None = None
    for raw in dump.splitlines():
        m = SYM_RE.match(raw)
        if m:
            name = m.group(1)
            # Strip version/plt suffixes for matching but keep original.
            current = SymbolDump(name=name)
            symbols[name] = current
            continue
        if current is None:
            continue
        current.lines.append(raw)
        hm = HEX_RE.match(raw)
        if hm:
            hex_bytes = hm.group(1).split()
            try:
                current.bytes_ += bytes(int(b, 16) for b in hex_bytes)
            except ValueError:
                pass
            current.text += " " + hm.group(2)
    return symbols


def _strip_plt(name: str) -> str:
    return name.split("@")[0]


def find_symbol(symbols: dict[str, SymbolDump], want: str) -> SymbolDump | None:
    if want in symbols:
        return symbols[want]
    for name, body in symbols.items():
        if _strip_plt(name) == want:
            return body
    return None


def first_opcode(data: bytes) -> int | None:
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b in LEGACY_PREFIXES or 0x40 <= b <= 0x4F:
            i += 1
            continue
        return b
    return None


def has_evex(data: bytes) -> bool:
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b in LEGACY_PREFIXES or 0x40 <= b <= 0x4F:
            i += 1
            continue
        if b == 0x62:
            return True
        if b in (0xC4, 0xC5):
            # VEX: skip 2- or 3-byte prefix
            i += 3 if b == 0xC4 else 2
            continue
        i += 1
    return False


def mnemonic_hits(text: str, names: tuple[str, ...]) -> list[str]:
    hits = []
    low = text.lower()
    for n in names:
        if re.search(r"(?:^|[^a-z0-9_])" + re.escape(n.lower()) + r"(?:$|[^a-z0-9_])", low):
            hits.append(n)
    return hits


@dataclass
class AuditFinding:
    symbol: str
    problem: str
    detail: str = ""


def audit_no_avx512(sym: SymbolDump) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    if has_evex(sym.bytes_):
        findings.append(AuditFinding(sym.name, "EVEX (0x62) prefix present", "AVX-512 encoding"))
    if ZMM_RE.search(sym.text):
        findings.append(AuditFinding(sym.name, "zmm register", ZMM_RE.findall(sym.text)[0]))
    if KREG_RE.search(sym.text):
        findings.append(AuditFinding(sym.name, "k-mask register", "k0-k7"))
    return findings


def audit_avx512f_only(sym: SymbolDump) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    hits = mnemonic_hits(sym.text, AVX512F_FORBIDDEN_MNEMONICS)
    for h in hits:
        findings.append(AuditFinding(sym.name, f"BW/DQ mnemonic {h}", "requires avx512bw or avx512dq"))
    # EVEX ymm is AVX-512VL. zmm is expected for avx512f.
    if YMM_RE.search(sym.text) and has_evex(sym.bytes_):
        # ymm in an avx512f-only function is suspicious if used with EVEX.
        # AVX2 ymm via VEX can appear in scalar tail / reduce helpers if -mavx2.
        # Flag only EVEX+ymm by scanning instruction text for vmovdqu64/vmovdqa64 ymm.
        low = sym.text.lower()
        if re.search(r"vmovdq[au]64\s+%?ymm", low) or re.search(r"\{k[0-7]\}.*%?ymm", low):
            findings.append(AuditFinding(sym.name, "AVX-512VL EVEX ymm", "requires avx512vl"))
    return findings


def audit_shared_object(so_path: Path | str) -> dict:
    dump = objdump_disassemble(so_path)
    symbols = parse_symbols(dump)
    findings: list[AuditFinding] = []
    missing: list[str] = []
    checked: list[str] = []

    def need(name: str) -> SymbolDump | None:
        body = find_symbol(symbols, name)
        if body is None:
            missing.append(name)
        return body

    for name in SCALAR_SYMBOLS:
        body = need(name)
        if body is None:
            continue
        checked.append(name)
        findings.extend(audit_no_avx512(body))

    for name in AVX2_SYMBOLS:
        body = need(name)
        if body is None:
            continue
        checked.append(name)
        findings.extend(audit_no_avx512(body))

    for name in AVX512F_SYMBOLS:
        body = need(name)
        if body is None:
            continue
        checked.append(name)
        findings.extend(audit_avx512f_only(body))

    return {
        "path": str(so_path),
        "checked": checked,
        "missing": missing,
        "findings": [{"symbol": f.symbol, "problem": f.problem, "detail": f.detail} for f in findings],
        "ok": not findings and not missing,
    }


def audit_rattle_avx2_sources() -> dict:
    """Source-level: x86-64-v3 blocks must be pure VEX AVX2 (vmovdqu/vpand)."""
    files = [
        HERE / "candidates" / "src" / "lib.rt",
        HERE / "candidates" / "avx2.rt",
    ]
    hits: list[str] = []
    v3 = re.compile(
        r'for\s+"x86-64-v3"\s*\{.*?vzeroupper',
        re.DOTALL,
    )
    for p in files:
        text = p.read_text()
        blocks = v3.findall(text)
        if not blocks:
            hits.append(f"{p.name}: missing x86-64-v3 machine_code block")
            continue
        for block in blocks:
            for tok in AVX2_FORBIDDEN_RATTLE:
                if tok in block:
                    hits.append(f"{p.name}: {tok} in x86-64-v3 block")
            if "vmovdqu " not in block or "vpand " not in block:
                hits.append(f"{p.name}: expected VEX vmovdqu/vpand in x86-64-v3 block")
    return {"hits": hits, "ok": not hits}


def audit_rattle_avx512f_sources() -> dict:
    """avx512_pred_tile machine_code must use kmovw/kandw (AVX-512F), not kmovq/kandq (BW)."""
    files = [
        HERE / "candidates" / "src" / "lib.rt",
        HERE / "candidates" / "avx512.rt",
    ]
    hits: list[str] = []
    required = ("kmovw", "kandw")
    forbidden = ("kmovq", "kandq", "kmovb", "kmovd")
    block_re = re.compile(
        r"asm fn avx512_pred_tile.*?machine_code \[(.*?)\n\s*\]",
        re.DOTALL,
    )
    for p in files:
        text = p.read_text()
        if "avx512_pred_tile" not in text:
            continue
        blocks = block_re.findall(text)
        if not blocks:
            hits.append(f"{p.name}: missing avx512_pred_tile machine_code")
            continue
        for block in blocks:
            for tok in forbidden:
                if re.search(r"\b" + tok + r"\b", block):
                    hits.append(f"{p.name}: forbidden {tok} in machine_code")
            for tok in required:
                if not re.search(r"\b" + tok + r"\b", block):
                    hits.append(f"{p.name}: missing {tok} in machine_code")
    return {"hits": hits, "ok": not hits}
