from __future__ import annotations

import json
from pathlib import Path

import pytest

from rattle_verified_search import SIMULATED_CI_LABEL
from rattle_verified_search.bench.runner import bench_verified, pick_winner
from rattle_verified_search.bench.workloads import (
    SEARCH_WORKLOADS,
    generate_affine_workload,
    generate_held_out_workloads,
)
from rattle_verified_search.cache.reuse import evaluate_reuse
from rattle_verified_search.cache.store import (
    CacheError,
    CacheIntegrityError,
    cache_artifacts_dir,
    lookup,
    put_winner,
)
from rattle_verified_search.candidates.generator import candidate_by_id
from rattle_verified_search.spec.lock import sha256_file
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
    size, sel, null, ent, _seed = SEARCH_WORKLOADS[0]
    wl = generate_affine_workload(
        size=size, seed=11, selectivity=sel, null_rate=null, entropy=ent
    )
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
    assert "GLOBAL" not in json.loads(cache.read_text())["entries"]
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
    misses = [r for r in rows if not r.cache_hit]
    assert hits, "held-out workloads sharing the search signature must hit"
    assert all(r.parity_ok for r in hits)
    assert any(r.speedup_vs_scalar is not None for r in hits)
    assert misses, "a distinct structural family must miss (no GLOBAL fallback)"
    assert all("no cache entry" in r.notes for r in misses)


def test_cache_sha256_mismatch_refuses_reuse(work_dir: Path) -> None:
    """F-103: re-hash the executable on every cache hit; mismatch refuses reuse."""
    verified = _verify_pair(work_dir)
    size, sel, null, ent, _seed = SEARCH_WORKLOADS[0]
    wl = generate_affine_workload(
        size=size, seed=11, selectivity=sel, null_rate=null, entropy=ent
    )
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
    doc = json.loads(cache.read_text(encoding="utf-8"))
    for entry in doc["entries"].values():
        entry["executable_sha256"] = "00" * 32
    cache.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    rows = evaluate_reuse(
        FILTERED_AFFINE_ID,
        cache,
        work_dir,
        mode=VerifierMode.DRY_RUN_CI,
        provenance=SIMULATED_CI_LABEL,
        warmup=1,
        trials=3,
        verified_by_id={v.candidate_id: v for v in verified if v.accepted},
    )
    hits = [r for r in rows if r.cache_hit]
    assert hits
    assert all("SHA-256 mismatch" in r.notes for r in hits)
    assert all(not r.parity_ok for r in hits)


def _mutate_binary(path: str | Path) -> None:
    p = Path(path)
    data = bytearray(p.read_bytes())
    data[-1] ^= 0xFF
    p.write_bytes(bytes(data))


def _snapshot_artifacts(cache: Path) -> dict[str, str]:
    artifacts = cache_artifacts_dir(cache)
    if not artifacts.is_dir():
        return {}
    return {p.name: sha256_file(p) for p in sorted(artifacts.iterdir()) if p.is_file()}


def _staging_leftovers(cache: Path) -> list[Path]:
    artifacts = cache_artifacts_dir(cache)
    if not artifacts.is_dir():
        return []
    return [p for p in artifacts.iterdir() if p.name.startswith(".put_winner_staging_")]


def _winner_and_scalar(work_dir: Path):
    verified = _verify_pair(work_dir)
    size, sel, null, ent, _seed = SEARCH_WORKLOADS[0]
    wl = generate_affine_workload(
        size=size, seed=11, selectivity=sel, null_rate=null, entropy=ent
    )
    benches = bench_verified(verified, FILTERED_AFFINE_ID, wl, warmup=1, trials=3, seed=1)
    by_id = {b.candidate_id: b for b in benches}
    winner = by_id["unrolled_4x"]
    scalar = by_id["scalar_baseline"]
    assert winner.executable_path and scalar.executable_path
    assert Path(winner.executable_path).resolve() != Path(scalar.executable_path).resolve()
    return wl, winner, scalar


def _put(
    cache: Path,
    winner,
    scalar,
    signature,
    *,
    speedup: float,
    recorded_winner: str | None = None,
    recorded_scalar: str | None = None,
):
    return put_winner(
        cache,
        winner,
        signature,
        speedup_vs_scalar=speedup,
        strategy_family="unrolled",
        transform_tags=["unroll4"],
        provenance=SIMULATED_CI_LABEL,
        scalar=scalar,
        recorded_winner_sha256=recorded_winner if recorded_winner is not None else winner.executable_sha256,
        recorded_scalar_sha256=recorded_scalar if recorded_scalar is not None else scalar.executable_sha256,
    )


def test_put_winner_refuses_mutated_winner_binary(work_dir: Path) -> None:
    """F-111 / EXT-14: mutated winner bytes must not inherit recorded verdict/speedup."""
    wl, winner, scalar = _winner_and_scalar(work_dir)
    cache = work_dir / "cache.json"
    recorded_winner = winner.executable_sha256
    recorded_scalar = scalar.executable_sha256
    _put(cache, winner, scalar, wl.signature, speedup=2.5)
    prior_index = cache.read_text(encoding="utf-8")
    prior_artifacts = _snapshot_artifacts(cache)
    prior = lookup(cache, wl.signature, provenance=SIMULATED_CI_LABEL)
    assert prior is not None
    assert prior.executable_sha256 == recorded_winner
    assert prior.speedup_vs_scalar == 2.5
    cached_exe = Path(str(prior.extra["cached_executable"]))
    assert sha256_file(cached_exe) == recorded_winner

    _mutate_binary(winner.executable_path)
    assert sha256_file(Path(winner.executable_path)) != recorded_winner

    with pytest.raises(CacheIntegrityError, match="winner executable SHA-256 mismatch"):
        _put(
            cache,
            winner,
            scalar,
            wl.signature,
            speedup=99.0,
            recorded_winner=recorded_winner,
            recorded_scalar=recorded_scalar,
        )

    assert cache.read_text(encoding="utf-8") == prior_index
    assert _snapshot_artifacts(cache) == prior_artifacts
    assert _staging_leftovers(cache) == []
    still = lookup(cache, wl.signature, provenance=SIMULATED_CI_LABEL)
    assert still is not None
    assert still.executable_sha256 == recorded_winner
    assert still.speedup_vs_scalar == 2.5
    assert still.winner_candidate_id == winner.candidate_id
    assert sha256_file(Path(str(still.extra["cached_executable"]))) == recorded_winner
    rows = evaluate_reuse(
        FILTERED_AFFINE_ID,
        cache,
        work_dir,
        mode=VerifierMode.DRY_RUN_CI,
        provenance=SIMULATED_CI_LABEL,
        warmup=1,
        trials=3,
    )
    hits = [r for r in rows if r.cache_hit]
    assert hits
    assert all(r.parity_ok for r in hits)
    assert all("SHA-256 mismatch" not in r.notes for r in hits)


def test_put_winner_refuses_mutated_scalar_binary(work_dir: Path) -> None:
    """F-111 / EXT-14: mutated scalar bytes must not inherit recorded verdict/speedup."""
    wl, winner, scalar = _winner_and_scalar(work_dir)
    cache = work_dir / "cache.json"
    recorded_winner = winner.executable_sha256
    recorded_scalar = scalar.executable_sha256
    _put(cache, winner, scalar, wl.signature, speedup=2.5)
    prior_index = cache.read_text(encoding="utf-8")
    prior_artifacts = _snapshot_artifacts(cache)
    prior = lookup(cache, wl.signature, provenance=SIMULATED_CI_LABEL)
    assert prior is not None
    cached_scalar = Path(str(prior.extra["cached_scalar_executable"]))
    assert prior.extra["cached_scalar_sha256"] == recorded_scalar
    assert sha256_file(cached_scalar) == recorded_scalar

    _mutate_binary(scalar.executable_path)
    assert sha256_file(Path(scalar.executable_path)) != recorded_scalar

    with pytest.raises(CacheIntegrityError, match="scalar executable SHA-256 mismatch"):
        _put(
            cache,
            winner,
            scalar,
            wl.signature,
            speedup=99.0,
            recorded_winner=recorded_winner,
            recorded_scalar=recorded_scalar,
        )

    assert cache.read_text(encoding="utf-8") == prior_index
    assert _snapshot_artifacts(cache) == prior_artifacts
    assert _staging_leftovers(cache) == []
    still = lookup(cache, wl.signature, provenance=SIMULATED_CI_LABEL)
    assert still is not None
    assert still.executable_sha256 == recorded_winner
    assert still.speedup_vs_scalar == 2.5
    assert still.extra["cached_scalar_sha256"] == recorded_scalar
    assert sha256_file(Path(str(still.extra["cached_scalar_executable"]))) == recorded_scalar
    rows = evaluate_reuse(
        FILTERED_AFFINE_ID,
        cache,
        work_dir,
        mode=VerifierMode.DRY_RUN_CI,
        provenance=SIMULATED_CI_LABEL,
        warmup=1,
        trials=3,
    )
    hits = [r for r in rows if r.cache_hit]
    assert hits
    assert all(r.parity_ok for r in hits)
    assert all(r.speedup_vs_scalar is not None for r in hits)
    assert all("SHA-256 mismatch" not in r.notes for r in hits)


def test_put_winner_matching_digests_round_trip(work_dir: Path) -> None:
    """F-111 / EXT-14: unchanged copies matching recorded digests still cache and reuse."""
    wl, winner, scalar = _winner_and_scalar(work_dir)
    cache = work_dir / "cache.json"
    recorded_winner = winner.executable_sha256
    recorded_scalar = scalar.executable_sha256
    entry = _put(
        cache,
        winner,
        scalar,
        wl.signature,
        speedup=1.75,
        recorded_winner=recorded_winner,
        recorded_scalar=recorded_scalar,
    )
    assert entry.executable_sha256 == recorded_winner
    assert entry.speedup_vs_scalar == 1.75
    hit = lookup(cache, wl.signature, provenance=SIMULATED_CI_LABEL)
    assert hit is not None
    assert hit.winner_candidate_id == winner.candidate_id
    assert hit.executable_sha256 == recorded_winner
    assert hit.output_sha256 == winner.output_sha256
    assert hit.speedup_vs_scalar == 1.75
    assert sha256_file(Path(str(hit.extra["cached_executable"]))) == recorded_winner
    assert hit.extra["cached_scalar_sha256"] == recorded_scalar
    assert sha256_file(Path(str(hit.extra["cached_scalar_executable"]))) == recorded_scalar
    assert _staging_leftovers(cache) == []
    rows = evaluate_reuse(
        FILTERED_AFFINE_ID,
        cache,
        work_dir,
        mode=VerifierMode.DRY_RUN_CI,
        provenance=SIMULATED_CI_LABEL,
        warmup=1,
        trials=3,
    )
    hits = [r for r in rows if r.cache_hit]
    assert hits
    assert all(r.parity_ok for r in hits)
    assert all(r.reused_candidate_id == winner.candidate_id for r in hits)
    assert any(r.speedup_vs_scalar is not None for r in hits)


def test_held_out_workloads_match_search_family_not_global() -> None:
    wls = generate_held_out_workloads(FILTERED_AFFINE_ID)
    search_keys = {
        generate_affine_workload(
            size=size, seed=seed, selectivity=sel, null_rate=null, entropy=ent
        ).signature.cache_key()
        for size, sel, null, ent, seed in SEARCH_WORKLOADS
    }
    held_keys = [w.signature.cache_key() for w in wls]
    assert search_keys <= set(held_keys)
    assert any(k not in search_keys for k in held_keys)
    sizes = {w.n for w in wls}
    ents = {w.signature.entropy_class for w in wls}
    seeds = {w.signature.seed for w in wls}
    assert len(sizes) > 1 and len(ents) > 1 and len(seeds) == len(wls)
