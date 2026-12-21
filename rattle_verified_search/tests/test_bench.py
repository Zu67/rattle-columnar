from __future__ import annotations

from pathlib import Path

from rattle_verified_search.bench.oracle import (
    AffineOutput,
    overflowing_mul3_add,
    overflowing_mul3_add_strength_reduced,
    filtered_affine_oracle,
    masked_dot_oracle,
)
from rattle_verified_search.bench.native import NATIVE_BASELINE_ID, NATIVE_FLAGS
from rattle_verified_search.bench.runner import bench_native_baseline, bench_verified, pick_winner
from rattle_verified_search.bench.stats import bootstrap_mean_ci, percentile, summarize_trials
from rattle_verified_search.bench.workloads import generate_affine_workload, generate_reduce_workload
from rattle_verified_search.candidates.generator import candidate_by_id
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import EntropyClass, VerifierMode
from rattle_verified_search.verifier.gate import verify_candidate


def test_stats_and_bootstrap_are_deterministic() -> None:
    xs = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(sorted(xs), 50) == 30.0
    a = bootstrap_mean_ci(xs, seed=1)
    b = bootstrap_mean_ci(xs, seed=1)
    assert a == b
    assert a[0] <= 30.0 <= a[1]
    st = summarize_trials(xs, warmup=1, bytes_touched=1_000_000, rows=1000, peak_rss_kb=12, seed=1)
    assert st.p50_ns == 30.0
    assert st.peak_rss_kb == 12
    assert st.gb_per_s > 0 and st.mrows_per_s > 0


def test_strength_reduce_matches_mul3_add() -> None:
    for ai, bi in [(0, 0), (1, 2), (-3, 9), (10**9, 3), (2**60, 5), (-(2**62), 3)]:
        v1, o1 = overflowing_mul3_add(ai, bi)
        v2, o2 = overflowing_mul3_add_strength_reduced(ai, bi)
        assert (v1, o1) == (v2, o2)


def test_oracle_self_test_vectors() -> None:
    out = filtered_affine_oracle(
        [50, 101, 200, 150, 101, 120],
        [10, 5, -100, 7, 0, 8],
        [0, 499, -10, 500, 0, 10],
        [39],
    )
    assert out == AffineOutput(3, (308, 500, 368), (1, 1, 1))
    red = masked_dot_oracle([2, 3, 4, 5, 6, 7], [10, 20, 30, 40, 50, 60], [63], [47], [1, 1, 0, 1, 1, 1])
    assert red.acc == 700 and red.ovf == 0


def test_bench_parity_and_randomized_order(work_dir: Path) -> None:
    ids = ["scalar_baseline", "unrolled_4x", "branchless_select"]
    verified = [
        verify_candidate(candidate_by_id(FILTERED_AFFINE_ID, cid), work_dir, VerifierMode.DRY_RUN_CI)
        for cid in ids
    ]
    assert all(v.accepted for v in verified)
    wl = generate_affine_workload(size=4096, seed=9, selectivity=0.2, null_rate=0.2, entropy=EntropyClass.RANDOM)
    benches = bench_verified(verified, FILTERED_AFFINE_ID, wl, warmup=1, trials=5, seed=3)
    assert len(benches) == 3
    shas = {b.output_sha256 for b in benches}
    assert len(shas) == 1
    assert all(b.parity_ok for b in benches)
    winner = pick_winner(benches)
    assert winner is not None
    assert winner.stats.peak_rss_kb >= 0
    assert winner.stats.p50_ns > 0


def test_native_o3_march_native_baseline(work_dir: Path) -> None:
    """F-101: GCC/Clang -O3 -march=native baselines timed with op=2."""
    wl = generate_affine_workload(
        size=2048, seed=9, selectivity=0.2, null_rate=0.2, entropy=EntropyClass.RANDOM
    )
    rows, cc = bench_native_baseline(
        FILTERED_AFFINE_ID, wl, work_dir, warmup=1, trials=3, seed=9
    )
    assert any(r.candidate_id == NATIVE_BASELINE_ID for r in rows)
    assert all(r.parity_ok for r in rows)
    assert cc.version
    primary = next(r for r in rows if r.candidate_id == NATIVE_BASELINE_ID)
    assert tuple(primary.compiler_flags) == NATIVE_FLAGS
    assert "-O3" in primary.compiler_flags and "-march=native" in primary.compiler_flags
    assert pick_winner(rows) is None, "native baseline must not win the search"


def test_bench_scale_includes_million_rows() -> None:
    from rattle_verified_search.bench.workloads import LARGE_N, generate_bench_scale_workloads

    wls = generate_bench_scale_workloads(FILTERED_AFFINE_ID)
    assert any(w.n == LARGE_N for w in wls)
