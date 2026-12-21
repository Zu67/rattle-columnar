from __future__ import annotations

from pathlib import Path

import pytest

from rattle_verified_search import SIMULATED_CI_LABEL
from rattle_verified_search.bench.runner import bench_verified, pick_winner
from rattle_verified_search.bench.workloads import generate_affine_workload, generate_held_out_workloads
from rattle_verified_search.cache.reuse import evaluate_reuse
from rattle_verified_search.cache.store import CacheError, lookup, put_winner
from rattle_verified_search.candidates.generator import candidate_by_id
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID
from rattle_verified_search.types import EntropyClass, VerifierMode
from rattle_verified_search.verifier.gate import verify_candidate


def _verify_pair(work_dir: Path, ids=("scalar_baseline", "unrolled_4x")):
    return [
        verify_candidate(candidate_by_id(FILTERED_AFFINE_ID, cid), work_dir, VerifierMode.DRY_RUN_CI)
        for cid in ids
    ]


def test_cache_put_lookup_and_provenance_mix(work_dir: Path) -> None:
    verified = _verify_pair(work_dir)
    wl = generate_affine_workload(size=2048, seed=1, selectivity=0.2, null_rate=0.2, entropy=EntropyClass.RANDOM)
    benches = bench_verified(verified, FILTERED_AFFINE_ID, wl, warmup=1, trials=3, seed=1)
    winner = pick_winner(benches)
    assert winner
    cache = work_dir / "cache.json"
    put_winner(
        cache,
        winner,
        wl.signature,
        speedup_vs_scalar=1.1,
        strategy_family="unrolled",
        transform_tags=["unroll4"],
        provenance=SIMULATED_CI_LABEL,
    )
    hit = lookup(cache, wl.signature, provenance=SIMULATED_CI_LABEL)
    assert hit is not None
    assert hit.winner_candidate_id == winner.candidate_id
    assert hit.executable_sha256 == winner.executable_sha256
    with pytest.raises(CacheError, match="mix|provenance"):
        lookup(cache, wl.signature, provenance="RATTLE_VERDICT")


def test_unseen_workload_reuse(work_dir: Path) -> None:
    verified = _verify_pair(work_dir)
    wl = generate_affine_workload(size=4096, seed=11, selectivity=0.2, null_rate=0.2, entropy=EntropyClass.RANDOM)
    benches = bench_verified(verified, FILTERED_AFFINE_ID, wl, warmup=1, trials=3, seed=1)
    winner = pick_winner(benches)
    cache = work_dir / "cache.json"
    put_winner(
        cache,
        winner,
        wl.signature,
        speedup_vs_scalar=1.0,
        strategy_family="unrolled",
        transform_tags=["unroll4"],
        provenance=SIMULATED_CI_LABEL,
    )
    rows = evaluate_reuse(
        FILTERED_AFFINE_ID,
        cache,
        work_dir,
        mode=VerifierMode.DRY_RUN_CI,
        provenance=SIMULATED_CI_LABEL,
        warmup=1,
        trials=3,
    )
    assert rows
    hits = [r for r in rows if r.cache_hit]
    assert hits, "expected GLOBAL or exact-key reuse on held-out workloads"
    assert all(r.parity_ok for r in hits)
    assert any(r.speedup_vs_scalar is not None for r in hits)


def test_held_out_workloads_vary_seed_size_entropy() -> None:
    wls = generate_held_out_workloads(FILTERED_AFFINE_ID)
    sizes = {w.n for w in wls}
    ents = {w.signature.entropy_class for w in wls}
    seeds = {w.signature.seed for w in wls}
    assert len(sizes) > 1 and len(ents) > 1 and len(seeds) == len(wls)
