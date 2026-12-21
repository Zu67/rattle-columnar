"""Unit tests for Track 3 CPUID filtering, verified-only dispatch, spec-hash
immutability, parity, and workload cache selection/fallback.

Mocked CPU profiles never touch this VM's real CPUID. C/Rattle execution is
covered by verify_hw_dispatch.py and test_isa_objdump.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rattle_hw_dispatch.cpuid import make_profile
from rattle_hw_dispatch.dispatcher import (
    Dispatcher,
    IsaIneligible,
    MissingRunner,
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
    spec_sha256_of_file,
)
from rattle_hw_dispatch.metadata import CandidateRecord
from rattle_hw_dispatch.reference import KernelOutput, filter_project_reduce, wrap64


@pytest.fixture
def spec_env(tmp_path: Path):
    p = tmp_path / "Lib.antt"
    p.write_bytes(b"track3-immutable-spec\n")
    return p, spec_sha256_of_file(p)


def _cand(
    cid: str,
    isa: str,
    flags: tuple[str, ...],
    *,
    status: str = "verified",
    spec: str,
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


def _all(h: str):
    return [
        _cand("fpr_i64.scalar_ref", "scalar", (), spec=h, symbol="scalar_ref"),
        _cand("fpr_i64.avx2", "avx2", ("avx2",), spec=h, symbol="avx2"),
        _cand("fpr_i64.avx512f", "avx512f", ("avx512f", "avx512bw"), spec=h, symbol="avx512f"),
        _cand(
            "fpr_i64.avx512vl_bw_dq",
            "avx512vl_bw_dq",
            ("avx512f", "avx512vl", "avx512bw", "avx512dq"),
            spec=h,
            symbol="avx512vl_bw_dq",
        ),
        _cand(
            "fpr_i64.avx512_vbmi2",
            "avx512_vbmi2",
            ("avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2"),
            spec=h,
            symbol="avx512_vbmi2",
        ),
    ]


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


def _disp(cands, cpu, spec_env, runners=None, **kw):
    path, h = spec_env
    return Dispatcher(
        cands,
        cpu,
        h,
        runners=runners,
        spec_path=path,
        **kw,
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


def test_cpu_scalar_only_filters_simd(spec_env):
    _, h = spec_env
    allc = _all(h)
    d = _disp(allc, CPU_SCALAR, spec_env, runners={c.candidate_id: _golden_runner for c in allc})
    assert _ids(d) == ["fpr_i64.scalar_ref"]
    with pytest.raises(IsaIneligible):
        d.check_candidate(allc[1])


def test_cpu_avx2_only_allows_scalar_and_avx2(spec_env):
    _, h = spec_env
    allc = _all(h)
    d = _disp(allc, CPU_AVX2, spec_env, runners={c.candidate_id: _golden_runner for c in allc})
    assert _ids(d) == ["fpr_i64.scalar_ref", "fpr_i64.avx2"]
    with pytest.raises(IsaIneligible):
        d.check_candidate(allc[2])


def test_cpu_avx512f_only_excludes_vl_and_vbmi2(spec_env):
    _, h = spec_env
    allc = _all(h)
    d = _disp(allc, CPU_AVX512F, spec_env, runners={c.candidate_id: _golden_runner for c in allc})
    # fpr_i64.avx512f also needs avx512bw: the proved Rattle tile uses BW kandq/kmovq.
    assert _ids(d) == ["fpr_i64.scalar_ref", "fpr_i64.avx2"]
    with pytest.raises(IsaIneligible):
        d.check_candidate(allc[3])
    with pytest.raises(IsaIneligible):
        d.check_candidate(allc[4])


def test_cpu_full_avx512_vbmi2_allows_all(spec_env):
    _, h = spec_env
    allc = _all(h)
    d = _disp(allc, CPU_FULL, spec_env, runners={c.candidate_id: _golden_runner for c in allc})
    assert _ids(d) == [c.candidate_id for c in allc]


def test_cpu_arm64_scalar_only(spec_env):
    _, h = spec_env
    allc = _all(h)
    d = _disp(allc, CPU_ARM, spec_env, runners={c.candidate_id: _golden_runner for c in allc})
    assert _ids(d) == ["fpr_i64.scalar_ref"]
    with pytest.raises(IsaIneligible, match="aarch64"):
        d.check_candidate(allc[1])
    with pytest.raises(IsaIneligible):
        d.check_candidate(allc[4])


def test_spec_hash_rejection(spec_env):
    path, h = spec_env
    bad = _cand("fpr_i64.scalar_ref", "scalar", (), spec="b" * 64)
    d = _disp([bad], CPU_SCALAR, spec_env, runners={bad.candidate_id: _golden_runner})
    with pytest.raises(SpecHashMismatch):
        d.check_candidate(bad)
    with pytest.raises(NoEligibleCandidate):
        a, b, c, bv = _payload()
        d.select(a, b, c, bv, empirical=False)


def test_ondisk_spec_mutation_rejected(spec_env):
    path, h = spec_env
    cand = _cand("fpr_i64.scalar_ref", "scalar", (), spec=h, symbol="scalar_ref")
    d = _disp([cand], CPU_SCALAR, spec_env, runners={cand.candidate_id: _golden_runner})
    a, b, c, bv = _payload()
    d.select(a, b, c, bv, empirical=False)
    path.write_bytes(b"track3-immutable-spec\nMUTATED\n")
    with pytest.raises(SpecHashMismatch):
        d.check_candidate(cand)
    with pytest.raises(NoEligibleCandidate):
        d.select(a, b, c, bv, empirical=False)


def test_missing_runner_fails_closed(spec_env):
    _, h = spec_env
    cand = _cand("fpr_i64.scalar_ref", "scalar", (), spec=h, symbol="scalar_ref")
    d = _disp([cand], CPU_SCALAR, spec_env, runners={})
    a, b, c, bv = _payload()
    with pytest.raises(MissingRunner, match="no runner registered"):
        d.select(a, b, c, bv, empirical=False)


def test_unverified_candidate_rejection(spec_env):
    _, h = spec_env
    pending = _cand("fpr_i64.scalar_ref", "scalar", (), status="pending_host_rattle", spec=h)
    unverified = _cand("fpr_i64.avx2", "avx2", ("avx2",), status="unverified", spec=h)
    d = _disp(
        [pending, unverified],
        CPU_AVX2,
        spec_env,
        runners={pending.candidate_id: _golden_runner, unverified.candidate_id: _golden_runner},
    )
    with pytest.raises(UnverifiedCandidate):
        d.check_candidate(pending)
    with pytest.raises(UnverifiedCandidate):
        d.check_candidate(unverified)
    with pytest.raises(NoEligibleCandidate):
        a, b, c, bv = _payload()
        d.select(a, b, c, bv, empirical=False)


def test_unverified_allowed_when_require_verified_false(spec_env):
    _, h = spec_env
    pending = _cand("fpr_i64.scalar_ref", "scalar", (), status="pending_host_rattle", spec=h)
    d = _disp(
        [pending],
        CPU_SCALAR,
        spec_env,
        runners={pending.candidate_id: _golden_runner},
        require_verified=False,
    )
    assert _ids(d) == ["fpr_i64.scalar_ref"]


def test_parity_mismatch_rejects_candidate(spec_env):
    _, h = spec_env
    scalar = _cand("fpr_i64.scalar_ref", "scalar", (), spec=h, symbol="scalar_ref")
    avx2 = _cand("fpr_i64.avx2", "avx2", ("avx2",), spec=h, symbol="avx2")
    runners = {
        scalar.candidate_id: _golden_runner,
        avx2.candidate_id: _buggy_runner,
    }
    d = _disp([scalar, avx2], CPU_AVX2, spec_env, runners=runners)
    a, b, c, bv = _payload()
    with pytest.raises(ParityMismatch, match="avx2"):
        d.select(a, b, c, bv, empirical=False)


def test_select_parity_matches_scalar_reference(spec_env):
    _, h = spec_env
    scalar = _cand("fpr_i64.scalar_ref", "scalar", (), spec=h, symbol="scalar_ref")
    avx2 = _cand("fpr_i64.avx2", "avx2", ("avx2",), spec=h, symbol="avx2")
    runners = {c.candidate_id: _golden_runner for c in (scalar, avx2)}
    d = _disp([scalar, avx2], CPU_AVX2, spec_env, runners=runners)
    a, b, c, bv = _payload()
    ref = filter_project_reduce(a, b, c, bv)
    dec = d.select(a, b, c, bv, empirical=False)
    assert dec.parity_digest == ref.digest()
    assert dec.candidate_id in {scalar.candidate_id, avx2.candidate_id}
    assert dec.cache_hit is False


def test_cache_hit_returns_stored_winner(spec_env, tmp_path: Path):
    _, h = spec_env
    cache = tmp_path / "disp.json"
    scalar = _cand("fpr_i64.scalar_ref", "scalar", (), spec=h, symbol="scalar_ref")
    avx2 = _cand("fpr_i64.avx2", "avx2", ("avx2",), spec=h, symbol="avx2")
    runners = {c.candidate_id: _golden_runner for c in (scalar, avx2)}
    d = _disp([scalar, avx2], CPU_AVX2, spec_env, runners=runners, cache_path=cache)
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


def test_cache_fallback_when_winner_no_longer_eligible(spec_env):
    _, h = spec_env
    scalar = _cand("fpr_i64.scalar_ref", "scalar", (), spec=h, symbol="scalar_ref")
    avx2 = _cand("fpr_i64.avx2", "avx2", ("avx2",), spec=h, symbol="avx2")
    runners = {c.candidate_id: _golden_runner for c in (scalar, avx2)}
    d_full = _disp([scalar, avx2], CPU_AVX2, spec_env, runners=runners)
    a, b, c, bv = _payload()
    d_full._cache[cache_key(CPU_AVX2, KERNEL_FILTER_PROJECT_REDUCE_I64, len(a), 0.5)] = {
        "candidate_id": avx2.candidate_id,
        "parity_digest": filter_project_reduce(a, b, c, bv).digest(),
        "median_ns": 1.0,
    }
    d_scalar = _disp([scalar, avx2], CPU_SCALAR, spec_env, runners=runners)
    d_scalar._cache = dict(d_full._cache)
    dec = d_scalar.select(a, b, c, bv, empirical=False, selectivity=0.5)
    assert dec.candidate_id == scalar.candidate_id
    assert dec.cache_hit is False


def test_cache_invalidated_on_parity_drift(spec_env):
    _, h = spec_env
    scalar = _cand("fpr_i64.scalar_ref", "scalar", (), spec=h, symbol="scalar_ref")
    a, b, c, bv = _payload()
    ref = filter_project_reduce(a, b, c, bv)
    d = _disp(
        [scalar],
        CPU_SCALAR,
        spec_env,
        runners={scalar.candidate_id: _golden_runner},
    )
    key = cache_key(CPU_SCALAR, KERNEL_FILTER_PROJECT_REDUCE_I64, len(a), 0.5)
    d._cache[key] = {
        "candidate_id": scalar.candidate_id,
        "parity_digest": "0" * 64,
        "median_ns": 1.0,
    }
    dec = d.select(a, b, c, bv, empirical=False, selectivity=0.5)
    assert dec.cache_hit is False
    assert dec.parity_digest == ref.digest()


def test_no_eligible_without_scalar_anchor(spec_env):
    _, h = spec_env
    avx2 = _cand("fpr_i64.avx2", "avx2", ("avx2",), spec=h, symbol="avx2")
    d = _disp([avx2], CPU_AVX2, spec_env, runners={avx2.candidate_id: _golden_runner})
    a, b, c, bv = _payload()
    with pytest.raises(NoEligibleCandidate, match="scalar reference"):
        d.select(a, b, c, bv, empirical=False)


def test_candidate_record_rejects_flag_isa_mismatch(spec_env):
    _, h = spec_env
    with pytest.raises(ValueError, match="required_cpuid_flags"):
        _cand("x", "avx2", (), spec=h)


def test_c_kernel_status_cannot_be_verified(spec_env):
    _, h = spec_env
    with pytest.raises(ValueError, match="unverified_c_baseline"):
        CandidateRecord(
            candidate_id="fpr_i64.scalar_ref",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=8,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=False,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=h,
            source_paths=("dummy.rt",),
            proof_paths=("dummy.antt",),
            verification_status="verified",
            c_symbol="scalar_ref",
            c_kernel_status="verified",
        )


def test_verification_status_cannot_be_c_baseline(spec_env):
    _, h = spec_env
    with pytest.raises(ValueError, match="cannot be unverified_c_baseline"):
        _cand("fpr_i64.scalar_ref", "scalar", (), status="unverified_c_baseline", spec=h)


def test_cpuid_mock_profiles_are_stable_signatures():
    s1 = CPU_FULL.signature
    s2 = make_profile(
        flags=("sse4_2", "popcnt", "bmi2", "avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2")
    ).signature
    assert s1 == s2
    assert CPU_ARM.signature != CPU_SCALAR.signature
    assert "aarch64" in CPU_ARM.signature
