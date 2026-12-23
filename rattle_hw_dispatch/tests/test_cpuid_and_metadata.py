"""Tests for CPUID procfs fallback and metadata schema loading."""

from __future__ import annotations

from rattle_hw_dispatch.cpuid import probe_procfs, _parse_cpuinfo_flags
from rattle_hw_dispatch.metadata import TARGET_ISAS, TRUSTED_COMPUTING_BASE, spec_sha256_of_file
from rattle_hw_dispatch.reference import filter_project_reduce, wrap64


def test_proc_cpuinfo_flag_aliases():
    text = "flags\t: fpu avx avx2 avx512f avx512dq avx512bw avx512vl avx512_vbmi2 sse4_2 popcnt bmi2\n"
    flags = _parse_cpuinfo_flags(text)
    assert "avx2" in flags
    assert "avx512f" in flags
    assert "avx512_vbmi2" in flags
    assert "sse4_2" in flags
    assert "bmi2" in flags


def test_procfs_probe_returns_profile():
    p = probe_procfs()
    assert p.arch
    assert p.source == "procfs"
    assert p.l1d_kib >= 0


def test_wrap64_matches_twos_complement():
    assert wrap64(1) == 1
    assert wrap64(-1) == -1
    assert wrap64(2**63) == -(2**63)
    assert wrap64(2**64 - 1) == -1


def test_reference_kernel_null_and_predicate():
    a = [150, 150, 0, 150]
    b = [1, 2, 3, 4]
    c = [10, 10, 10, 10]
    bv = bytes([0b00001001])  # rows 0 and 3 valid
    out = filter_project_reduce(a, b, c, bv)
    assert out.written == 2
    assert out.values == (150 * 3 + 1, 150 * 3 + 4)
    assert out.reduce_sum == (150 * 3 + 1) + (150 * 3 + 4)


def test_target_isa_set_is_exact():
    assert TARGET_ISAS == (
        "scalar",
        "avx2",
        "avx512f",
        "avx512vl_bw_dq",
        "avx512_vbmi2",
    )


def test_spec_file_hashes_if_present():
    from rattle_hw_dispatch.metadata import SPEC_PATH

    if SPEC_PATH.exists() and SPEC_PATH.stat().st_size > 0:
        h = spec_sha256_of_file()
        assert len(h) == 64


def test_tcb_is_documented():
    assert any("cpuid_probe.c" in item for item in TRUSTED_COMPUTING_BASE)
    assert any("unverified_c_baseline" in item for item in TRUSTED_COMPUTING_BASE)
