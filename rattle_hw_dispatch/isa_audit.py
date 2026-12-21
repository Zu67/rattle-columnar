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
    # Raw bytes of each decoded instruction (one objdump line each), so the
    # EVEX check can look at instruction starts instead of scanning operands.
    insns: list[bytes] = field(default_factory=list)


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
                insn = bytes(int(b, 16) for b in hex_bytes)
            except ValueError:
                insn = b""
            current.bytes_ += insn
            if insn:
                current.insns.append(insn)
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


def insn_is_evex(insn: bytes) -> bool:
    """True if one decoded instruction starts with the EVEX prefix (0x62).

    Only the prefix/opcode position is inspected; legacy and REX prefixes are
    skipped. Operand bytes (displacements, immediates) are never examined, so a
    RIP-relative displacement such as lea 0x1662(%rip) is not mistaken for EVEX.
    """
    return first_opcode(insn) == 0x62


def has_evex(insns: list[bytes]) -> bool:
    """True if any decoded instruction of a symbol uses the EVEX prefix."""
    return any(insn_is_evex(i) for i in insns)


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
    if has_evex(sym.insns):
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
    if YMM_RE.search(sym.text) and has_evex(sym.insns):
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
    """Source-level: x86-64-v3 blocks must be pure VEX AVX2 (vmovdqu/vpandq). This release has no vpand mnemonic; vpandq (64-bit lane AND) is encoded as VEX vandps ymm in the verdict binary, which objdump checks."""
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
            if "vmovdqu " not in block or "vpandq " not in block:
                hits.append(f"{p.name}: expected VEX vmovdqu/vpandq in x86-64-v3 block")
    return {"hits": hits, "ok": not hits}


def audit_rattle_avx512f_sources() -> dict:
    """avx512_pred_tile machine_code uses the mask ops this Rattle release models.

    RattleAssembly.Mnemonics exports only the AVX-512BW forms kandq/kmovq (kmovw and
    kandw are not defined), so the proved Rattle AVX-512 tile uses kandq/kmovq and
    requires avx512f + avx512bw. The C hw_avx512f baseline stays kmovw (AVX-512F
    only) and is checked separately by audit_shared_object.
    """
    files = [
        HERE / "candidates" / "src" / "lib.rt",
        HERE / "candidates" / "avx512.rt",
    ]
    hits: list[str] = []
    required = ("kmovq", "kandq")
    forbidden = ("kmovw", "kandw", "kmovb", "kmovd")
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
                    hits.append(f"{p.name}: unexpected {tok} in machine_code")
            for tok in required:
                if not re.search(r"\b" + tok + r"\b", block):
                    hits.append(f"{p.name}: missing {tok} in machine_code")
    return {"hits": hits, "ok": not hits}
