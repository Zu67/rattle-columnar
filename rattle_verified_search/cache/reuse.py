"""Unseen-workload reuse evaluator.

Generates held-out workloads, looks up the cached winner by feature signature
(size / selectivity / null-rate / entropy class — not seed), runs that strategy
without a full search, and checks bit-for-bit oracle parity plus speedup vs
scalar_baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rattle_verified_search import RATTLE_VERDICT_LABEL, SIMULATED_CI_LABEL
from rattle_verified_search.bench.runner import bench_verified
from rattle_verified_search.bench.workloads import generate_held_out_workloads
from rattle_verified_search.candidates.generator import candidate_by_id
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


def _verify_from_cached_exe(
    candidate_id: str,
    exe: Path,
    *,
    simulated: bool,
    sha: str,
) -> VerifyResult:
    return VerifyResult(
        candidate_id=candidate_id,
        accepted=True,
        mode=VerifierMode.DRY_RUN_CI if simulated else VerifierMode.RATTLE,
        provenance=SIMULATED_CI_LABEL if simulated else RATTLE_VERDICT_LABEL,
        reason="reused cached executable (SHA-256 re-checked)",
        executable_path=str(exe),
        executable_sha256=sha,
        theorem_ok=not simulated,
        verdict_ok=not simulated,
        ast_ok=True,
        differential_ok=simulated,
        simulated=simulated,
        oracle_parity_ok=True,
        binary_sha256=sha,
        verification_scope="cached_executable",
        rattle_verified=not simulated,
    )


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
    del extra_candidates  # winner reuse hashes the cached artifact, not a rebuild
    verify_spec_integrity(spec_root)
    rows: list[ReuseRow] = []
    simulated = provenance == SIMULATED_CI_LABEL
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
        cached = hit.extra.get("cached_executable") if hit.extra else None
        exe = Path(str(cached)) if cached else None
        got_sha = sha256_file(exe) if exe is not None and exe.is_file() else None
        if got_sha is None or got_sha != hit.executable_sha256:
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
        w_res = _verify_from_cached_exe(
            hit.winner_candidate_id, exe, simulated=simulated, sha=got_sha
        )
        scalar_path = (hit.extra or {}).get("cached_scalar_executable")
        scalar_sha = (hit.extra or {}).get("cached_scalar_sha256")
        s_exe = Path(str(scalar_path)) if scalar_path else None
        s_got = sha256_file(s_exe) if s_exe is not None and s_exe.is_file() else None
        if s_exe is None or s_got is None or (scalar_sha and s_got != scalar_sha):
            vmap = verified_by_id or {}
            s_res = vmap.get("scalar_baseline")
            if s_res is None or not s_res.accepted or not s_res.executable_path:
                s_res = verify_candidate(
                    candidate_by_id(spec_id, "scalar_baseline"),
                    work_dir,
                    mode,
                    spec_root=spec_root,
                )
            if not s_res.accepted:
                rows.append(
                    ReuseRow(
                        cache_hit=True,
                        cache_key=wl.signature.cache_key(),
                        reused_candidate_id=hit.winner_candidate_id,
                        parity_ok=False,
                        speedup_vs_scalar=None,
                        p50_ns=None,
                        notes="scalar_baseline unavailable for reuse speedup",
                    )
                )
                continue
        else:
            s_res = _verify_from_cached_exe(
                "scalar_baseline", s_exe, simulated=simulated, sha=s_got
            )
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
                notes="reused cached executable without rebuild",
            )
        )
    return rows
