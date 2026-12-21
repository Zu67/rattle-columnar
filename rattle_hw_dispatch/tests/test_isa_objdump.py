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


def test_rattle_avx512f_uses_kmovw_kandw():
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
