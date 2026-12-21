"""Unit tests for Track 3 CPUID filtering, verified-only dispatch, spec-hash
immutability, parity, and workload cache selection/fallback.

Mocked CPU profiles never touch this VM's real CPUID. C/Rattle execution is
covered by verify_hw_dispatch.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rattle_hw_dispatch.cpuid import make_profile
from rattle_hw_dispatch.dispatcher import (
    Dispatcher,
    IsaIneligible,
    NoEligibleCandidate,
    ParityMismatch,
    SpecHashMismatch,
    UnverifiedCandidate,
    cache_key,
    row_count_bucket,
    selectivity_bucket,
)
from rattle_hw_dispatch.metadata import (
    KERNEL_FILTER_PROJECT_REDUCE_I64,
    CandidateRecord,
    VerificationStatus,
)
from rattle_hw_dispatch.reference import KernelOutput, filter_project_reduce, wrap64

SPEC = "a" * 64
SPEC_OTHER = "b" * 64


def _cand(
    cid: str,
    isa: str,
    flags: tuple[str, ...],
    *,
    status: str = "verified",
    spec: str = SPEC,
    symbol: str = "",
) -> CandidateRecord:
    return CandidateRecord(
        candidate_id=cid,
        kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
        target_isa=isa,
        required_cpuid_flags=flags,
        alignment_bytes=8 if isa == "scalar" else (32 if isa == "avx2" else 64),
        unroll_factor=1,
        fusion_strategy="filter_project_reduce",
        branchless=isa != "scalar",
        bounds_check_eliminated=True,
        null_check_eliminated=True,
        spec_sha256=spec,
        source_paths=("dummy.rt",),
        proof_paths=("dummy.antt",),
        verification_status=status,
        c_symbol=symbol or cid,
    )


SCALAR = _cand("fpr_i64.scalar_ref", "scalar", (), symbol="scalar_ref")
AVX2 = _cand("fpr_i64.avx2", "avx2", ("avx2",), symbol="avx2")
AVX512F = _cand("fpr_i64.avx512f", "avx512f", ("avx512f",), symbol="avx512f")
AVX512VL = _cand(
    "fpr_i64.avx512vl_bw_dq",
    "avx512vl_bw_dq",
    ("avx512f", "avx512vl", "avx512bw", "avx512dq"),
    symbol="avx512vl_bw_dq",
)
AVX512VBMI2 = _cand(
    "fpr_i64.avx512_vbmi2",
    "avx512_vbmi2",
    ("avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2"),
    symbol="avx512_vbmi2",
)
ALL = [SCALAR, AVX2, AVX512F, AVX512VL, AVX512VBMI2]

CPU_SCALAR = make_profile(flags=("sse4_2", "popcnt"))
CPU_AVX2 = make_profile(flags=("sse4_2", "popcnt", "bmi2", "avx2"))
CPU_AVX512F = make_profile(flags=("sse4_2", "popcnt", "bmi2", "avx2", "avx512f"))
CPU_FULL = make_profile(
    flags=("sse4_2", "popcnt", "bmi2", "avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2")
)
CPU_ARM = make_profile(arch="aarch64", vendor="ARM", flags=())


def _payload(n: int = 32, sel_every: int = 4) -> tuple[list[int], list[int], list[int], bytes]:
    a, b, c = [], [], []
    bits = bytearray((n + 7) // 8)
    for i in range(n):
        if i % sel_every == 0:
            a.append(150)
            c.append(10)
        else:
            a.append(0)
            c.append(10)
        b.append(i)
        bits[i >> 3] |= 1 << (i & 7)
    return a, b, c, bytes(bits)


def _golden_runner(a, b, c, bv, _unroll=1) -> KernelOutput:
    return filter_project_reduce(list(a), list(b), list(c), bytes(bv))


def _buggy_runner(a, b, c, bv, _unroll=1) -> KernelOutput:
    ref = filter_project_reduce(list(a), list(b), list(c), bytes(bv))
    if ref.written == 0:
        return KernelOutput(written=1, values=(1,), reduce_sum=1)
    return KernelOutput(
        written=ref.written,
        values=tuple(wrap64(v + 1) for v in ref.values),
        reduce_sum=wrap64(ref.reduce_sum + 1),
    )


def _ids(d: Dispatcher) -> list[str]:
    return [c.candidate_id for c in d.eligible()]


def test_row_and_selectivity_buckets():
    assert row_count_bucket(1) == 4096
    assert row_count_bucket(4096) == 4096
    assert row_count_bucket(4097) == 16384
    assert row_count_bucket(20_000_000) == 16777216
    assert selectivity_bucket(0.0) == 0.01
    assert selectivity_bucket(0.01) == 0.01
    assert selectivity_bucket(0.02) == 0.125
    assert selectivity_bucket(0.9) == 0.90
    assert selectivity_bucket(1.0) == 0.90


def test_cpu_scalar_only_filters_simd():
    d = Dispatcher(ALL, CPU_SCALAR, SPEC, runners={c.candidate_id: _golden_runner for c in ALL})
    assert _ids(d) == ["fpr_i64.scalar_ref"]
    with pytest.raises(IsaIneligible):
        d.check_candidate(AVX2)


def test_cpu_avx2_only_allows_scalar_and_avx2():
    d = Dispatcher(ALL, CPU_AVX2, SPEC, runners={c.candidate_id: _golden_runner for c in ALL})
    assert _ids(d) == ["fpr_i64.scalar_ref", "fpr_i64.avx2"]
    with pytest.raises(IsaIneligible):
        d.check_candidate(AVX512F)


def test_cpu_avx512f_only_excludes_vl_and_vbmi2():
    d = Dispatcher(ALL, CPU_AVX512F, SPEC, runners={c.candidate_id: _golden_runner for c in ALL})
    assert _ids(d) == ["fpr_i64.scalar_ref", "fpr_i64.avx2", "fpr_i64.avx512f"]
    with pytest.raises(IsaIneligible):
        d.check_candidate(AVX512VL)
    with pytest.raises(IsaIneligible):
        d.check_candidate(AVX512VBMI2)


def test_cpu_full_avx512_vbmi2_allows_all():
    d = Dispatcher(ALL, CPU_FULL, SPEC, runners={c.candidate_id: _golden_runner for c in ALL})
    assert _ids(d) == [c.candidate_id for c in ALL]


def test_cpu_arm64_scalar_only():
    d = Dispatcher(ALL, CPU_ARM, SPEC, runners={c.candidate_id: _golden_runner for c in ALL})
    assert _ids(d) == ["fpr_i64.scalar_ref"]
    with pytest.raises(IsaIneligible, match="aarch64"):
        d.check_candidate(AVX2)
    with pytest.raises(IsaIneligible):
        d.check_candidate(AVX512VBMI2)


def test_spec_hash_rejection():
    bad = _cand("fpr_i64.scalar_ref", "scalar", (), spec=SPEC_OTHER)
    d = Dispatcher([bad], CPU_SCALAR, SPEC, runners={bad.candidate_id: _golden_runner})
    with pytest.raises(SpecHashMismatch):
        d.check_candidate(bad)
    with pytest.raises(NoEligibleCandidate):
        a, b, c, bv = _payload()
        d.select(a, b, c, bv, empirical=False)


def test_unverified_candidate_rejection():
    pending = _cand("fpr_i64.scalar_ref", "scalar", (), status="pending_host_rattle")
    unverified = _cand("fpr_i64.avx2", "avx2", ("avx2",), status="unverified")
    d = Dispatcher(
        [pending, unverified],
        CPU_AVX2,
        SPEC,
        runners={pending.candidate_id: _golden_runner, unverified.candidate_id: _golden_runner},
    )
    with pytest.raises(UnverifiedCandidate):
        d.check_candidate(pending)
    with pytest.raises(UnverifiedCandidate):
        d.check_candidate(unverified)
    with pytest.raises(NoEligibleCandidate):
        a, b, c, bv = _payload()
        d.select(a, b, c, bv, empirical=False)


def test_unverified_allowed_when_require_verified_false():
    pending = _cand("fpr_i64.scalar_ref", "scalar", (), status="pending_host_rattle")
    d = Dispatcher(
        [pending],
        CPU_SCALAR,
        SPEC,
        runners={pending.candidate_id: _golden_runner},
        require_verified=False,
    )
    assert _ids(d) == ["fpr_i64.scalar_ref"]


def test_parity_mismatch_rejects_candidate():
    runners = {
        SCALAR.candidate_id: _golden_runner,
        AVX2.candidate_id: _buggy_runner,
    }
    d = Dispatcher([SCALAR, AVX2], CPU_AVX2, SPEC, runners=runners)
    a, b, c, bv = _payload()
    with pytest.raises(ParityMismatch, match="avx2"):
        d.select(a, b, c, bv, empirical=False)


def test_select_parity_matches_scalar_reference():
    runners = {c.candidate_id: _golden_runner for c in (SCALAR, AVX2)}
    d = Dispatcher([SCALAR, AVX2], CPU_AVX2, SPEC, runners=runners)
    a, b, c, bv = _payload()
    ref = filter_project_reduce(a, b, c, bv)
    dec = d.select(a, b, c, bv, empirical=False)
    assert dec.parity_digest == ref.digest()
    assert dec.candidate_id in {SCALAR.candidate_id, AVX2.candidate_id}
    assert dec.cache_hit is False


def test_cache_hit_returns_stored_winner(tmp_path: Path):
    cache = tmp_path / "disp.json"
    runners = {c.candidate_id: _golden_runner for c in (SCALAR, AVX2)}
    d = Dispatcher([SCALAR, AVX2], CPU_AVX2, SPEC, runners=runners, cache_path=cache)
    a, b, c, bv = _payload(n=64, sel_every=2)
    first = d.select(a, b, c, bv, empirical=False)
    assert cache.exists()
    stored = json.loads(cache.read_text())
    key = cache_key(CPU_AVX2, KERNEL_FILTER_PROJECT_REDUCE_I64, len(a), 0.5)
    assert key in stored
    second = d.select(a, b, c, bv, empirical=False)
    assert second.cache_hit is True
    assert second.candidate_id == first.candidate_id
    assert second.parity_digest == first.parity_digest


def test_cache_fallback_when_winner_no_longer_eligible(tmp_path: Path):
    cache = tmp_path / "disp.json"
    runners = {c.candidate_id: _golden_runner for c in (SCALAR, AVX2)}
    d_full = Dispatcher([SCALAR, AVX2], CPU_AVX2, SPEC, runners=runners, cache_path=cache)
    a, b, c, bv = _payload()
    d_full._cache[cache_key(CPU_AVX2, KERNEL_FILTER_PROJECT_REDUCE_I64, len(a), 0.5)] = {
        "candidate_id": AVX2.candidate_id,
        "parity_digest": filter_project_reduce(a, b, c, bv).digest(),
        "median_ns": 1.0,
    }
    # Same cache file, but a scalar-only CPU cannot use the AVX2 winner.
    d_scalar = Dispatcher(
        [SCALAR, AVX2], CPU_SCALAR, SPEC, runners=runners, cache_path=None
    )
    d_scalar._cache = dict(d_full._cache)
    dec = d_scalar.select(a, b, c, bv, empirical=False, selectivity=0.5)
    assert dec.candidate_id == SCALAR.candidate_id
    assert dec.cache_hit is False


def test_cache_invalidated_on_parity_drift(tmp_path: Path):
    cache = tmp_path / "disp.json"
    a, b, c, bv = _payload()
    ref = filter_project_reduce(a, b, c, bv)
    d = Dispatcher(
        [SCALAR],
        CPU_SCALAR,
        SPEC,
        runners={SCALAR.candidate_id: _golden_runner},
        cache_path=cache,
    )
    key = cache_key(CPU_SCALAR, KERNEL_FILTER_PROJECT_REDUCE_I64, len(a), 0.5)
    d._cache[key] = {
        "candidate_id": SCALAR.candidate_id,
        "parity_digest": "0" * 64,
        "median_ns": 1.0,
    }
    dec = d.select(a, b, c, bv, empirical=False, selectivity=0.5)
    assert dec.cache_hit is False
    assert dec.parity_digest == ref.digest()


def test_no_eligible_without_scalar_anchor():
    d = Dispatcher([AVX2], CPU_AVX2, SPEC, runners={AVX2.candidate_id: _golden_runner})
    a, b, c, bv = _payload()
    with pytest.raises(NoEligibleCandidate, match="scalar reference"):
        d.select(a, b, c, bv, empirical=False)


def test_candidate_record_rejects_flag_isa_mismatch():
    with pytest.raises(ValueError, match="required_cpuid_flags"):
        _cand("x", "avx2", ())


def test_cpuid_mock_profiles_are_stable_signatures():
    s1 = CPU_FULL.signature
    s2 = make_profile(
        flags=("sse4_2", "popcnt", "bmi2", "avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2")
    ).signature
    assert s1 == s2
    assert CPU_ARM.signature != CPU_SCALAR.signature
    assert "aarch64" in CPU_ARM.signature
