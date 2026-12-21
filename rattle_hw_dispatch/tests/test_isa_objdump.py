"""Disassembly + Rattle-source ISA gating tests (gcc and clang)."""

from __future__ import annotations

import pytest

from rattle_hw_dispatch.c_kernels import compile_kernels, load_kernels
from rattle_hw_dispatch.cpuid import probe_host
from rattle_hw_dispatch.isa_audit import (
    audit_rattle_avx2_sources,
    audit_rattle_avx512f_sources,
    audit_shared_object,
)


@pytest.mark.parametrize("cc", ["gcc", "clang"])
def test_objdump_isa_gating(cc: str):
    so = compile_kernels(cc)
    report = audit_shared_object(so)
    assert report["missing"] == [], report
    assert report["findings"] == [], report
    assert report["ok"] is True


def test_rattle_avx2_is_pure_vex():
    report = audit_rattle_avx2_sources()
    assert report["ok"], report


def test_rattle_avx512_tile_uses_modeled_kmovq_kandq():
    report = audit_rattle_avx512f_sources()
    assert report["ok"], report


def test_hw_kernel_supported_matches_host_cpuid():
    so = compile_kernels("gcc")
    lib = load_kernels(so)
    cpu = probe_host()
    assert lib.hw_kernel_supported(b"scalar_ref") == 1
    assert lib.hw_kernel_supported(b"not_a_kernel") == 0
    avx2 = bool(cpu.has("avx2") and cpu.os_avx)
    avx512f = bool(cpu.has("avx512f") and cpu.os_avx512)
    vl = bool(
        cpu.has_all(("avx512f", "avx512vl", "avx512bw", "avx512dq")) and cpu.os_avx512
    )
    vbmi2 = bool(
        cpu.has_all(("avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2"))
        and cpu.os_avx512
    )
    assert lib.hw_kernel_supported(b"avx2") == int(avx2)
    assert lib.hw_kernel_supported(b"avx512f") == int(avx512f)
    assert lib.hw_kernel_supported(b"avx512vl_bw_dq") == int(vl)
    assert lib.hw_kernel_supported(b"avx512_vbmi2") == int(vbmi2)


def test_evex_check_ignores_displacement_byte_0x62():
    """A 0x62 byte inside an operand is not an EVEX prefix."""
    from rattle_hw_dispatch.isa_audit import has_evex, parse_symbols

    dump = """
0000000000002900 <hw_kernel_supported>:
    2900:	55                   	push   %rbp
    2a2f:	48 8d 35 62 16 00 00 	lea    0x1662(%rip),%rsi        # 4098 <_fini+0x1080>
    2a36:	48 89 df             	mov    %rbx,%rdi
    2a39:	e8 42 e6 ff ff       	call   1080 <strcmp@plt>
"""
    sym = parse_symbols(dump)["hw_kernel_supported"]
    assert len(sym.insns) == 4
    assert has_evex(sym.insns) is False


def test_evex_check_detects_real_evex_prefix():
    """EVEX-encoded instructions (plain or after a legacy prefix) are flagged."""
    from rattle_hw_dispatch.isa_audit import has_evex, parse_symbols

    dump = """
0000000000003000 <hw_avx2>:
    3000:	c5 fe 6f 07          	vmovdqu (%rdi),%ymm0
    3004:	62 f1 fe 28 6f 07    	vmovdqu64 (%rdi),%ymm0
"""
    sym = parse_symbols(dump)["hw_avx2"]
    assert has_evex(sym.insns) is True
    assert has_evex(sym.insns[:1]) is False

    prefixed = """
0000000000003100 <hw_scalar_ref>:
    3100:	66 62 f1 fd 08 6f 07 	vmovdqa64 (%rdi),%xmm0
"""
    sym2 = parse_symbols(prefixed)["hw_scalar_ref"]
    assert has_evex(sym2.insns) is True
