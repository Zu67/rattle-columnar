"""Unseen-workload reuse evaluator.

Generates held-out workloads, looks up the cached winner by feature signature
(size / selectivity / null-rate / entropy class — not seed), runs that strategy
without a full search, and checks bit-for-bit oracle parity plus speedup vs
scalar_baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rattle_verified_search.bench.runner import bench_verified, pick_winner
from rattle_verified_search.bench.workloads import generate_held_out_workloads
from rattle_verified_search.candidates.generator import candidate_by_id, generate_candidates
from rattle_verified_search.spec.lock import sha256_file, verify_spec_integrity
from rattle_verified_search.types import VerifierMode, VerifyResult
from rattle_verified_search.verifier.gate import verify_candidate
from rattle_verified_search.cache.store import lookup


@dataclass(frozen=True)
class ReuseRow:
    cache_hit: bool
    cache_key: str
    reused_candidate_id: str | None
    parity_ok: bool
    speedup_vs_scalar: float | None
    p50_ns: float | None
    notes: str


def evaluate_reuse(
    spec_id: str,
    cache_path: Path,
    work_dir: Path,
    *,
    mode: VerifierMode,
    provenance: str,
    warmup: int = 1,
    trials: int = 5,
    spec_root: Path | None = None,
    extra_candidates: dict[str, object] | None = None,
    verified_by_id: dict[str, VerifyResult] | None = None,
) -> list[ReuseRow]:
    verify_spec_integrity(spec_root)
    rows: list[ReuseRow] = []
    pool = {c.metadata.candidate_id: c for c in generate_candidates(spec_id)}
    if extra_candidates:
        pool.update(extra_candidates)  # type: ignore[arg-type]
    for wl in generate_held_out_workloads(spec_id):
        hit = lookup(cache_path, wl.signature, provenance=provenance, spec_root=spec_root)
        if hit is None:
            rows.append(
                ReuseRow(
                    cache_hit=False,
                    cache_key=wl.signature.cache_key(),
                    reused_candidate_id=None,
                    parity_ok=False,
                    speedup_vs_scalar=None,
                    p50_ns=None,
                    notes="no cache entry for this feature signature",
                )
            )
            continue
        winner = pool[hit.winner_candidate_id]
        scalar = pool["scalar_baseline"]
        vmap = verified_by_id or {}
        w_res = vmap.get(hit.winner_candidate_id) or verify_candidate(winner, work_dir, mode, spec_root=spec_root)
        s_res = vmap.get("scalar_baseline") or verify_candidate(scalar, work_dir, mode, spec_root=spec_root)
        if not w_res.accepted or not s_res.accepted:
            rows.append(
                ReuseRow(
                    cache_hit=True,
                    cache_key=wl.signature.cache_key(),
                    reused_candidate_id=hit.winner_candidate_id,
                    parity_ok=False,
                    speedup_vs_scalar=None,
                    p50_ns=None,
                    notes="cached strategy failed re-verification",
                )
            )
            continue
        exe_path = Path(w_res.executable_path) if w_res.executable_path else None
        got_sha = sha256_file(exe_path) if exe_path and exe_path.is_file() else None
        if got_sha != hit.executable_sha256:
            rows.append(
                ReuseRow(
                    cache_hit=True,
                    cache_key=wl.signature.cache_key(),
                    reused_candidate_id=hit.winner_candidate_id,
                    parity_ok=False,
                    speedup_vs_scalar=None,
                    p50_ns=None,
                    notes=(
                        "cached executable SHA-256 mismatch; refusing reuse "
                        f"(cached={hit.executable_sha256} got={got_sha})"
                    ),
                )
            )
            continue
        benches = bench_verified(
            [w_res, s_res],
            spec_id,
            wl,
            warmup=warmup,
            trials=trials,
            seed=wl.signature.seed,
            spec_root=spec_root,
        )
        by_id = {b.candidate_id: b for b in benches}
        if hit.winner_candidate_id not in by_id or "scalar_baseline" not in by_id:
            rows.append(
                ReuseRow(
                    cache_hit=True,
                    cache_key=wl.signature.cache_key(),
                    reused_candidate_id=hit.winner_candidate_id,
                    parity_ok=False,
                    speedup_vs_scalar=None,
                    p50_ns=None,
                    notes="parity failure on held-out workload",
                )
            )
            continue
        w_b = by_id[hit.winner_candidate_id]
        s_b = by_id["scalar_baseline"]
        speedup = (s_b.stats.p50_ns / w_b.stats.p50_ns) if w_b.stats.p50_ns else None
        rows.append(
            ReuseRow(
                cache_hit=True,
                cache_key=wl.signature.cache_key(),
                reused_candidate_id=hit.winner_candidate_id,
                parity_ok=w_b.parity_ok,
                speedup_vs_scalar=speedup,
                p50_ns=w_b.stats.p50_ns,
                notes="reused without full search",
            )
        )
    return rows
