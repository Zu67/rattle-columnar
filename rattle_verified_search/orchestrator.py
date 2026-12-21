"""End-to-end Track 4 search: lock → generate → verify → bench → cache → reuse."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rattle_verified_search import RATTLE_VERDICT_LABEL, SIMULATED_CI_LABEL
from rattle_verified_search.bench.runner import bench_native_baseline, bench_verified, pick_winner
from rattle_verified_search.bench.workloads import generate_search_workloads
from rattle_verified_search.cache.reuse import ReuseRow, evaluate_reuse
from rattle_verified_search.cache.store import put_winner
from rattle_verified_search.candidates.generator import generate_candidates
from rattle_verified_search.plugins.protocol import AIStrategyPlugin
from rattle_verified_search.plugins.sandbox import SandboxGuard
from rattle_verified_search.spec.lock import verify_spec_integrity
from rattle_verified_search.spec.metadata import spec_metadata
from rattle_verified_search.types import (
    Candidate,
    SearchReport,
    VerifyResult,
    VerifierMode,
)
from rattle_verified_search import default_thread_count
from rattle_verified_search.verifier.gate import (
    audit_negative_controls,
    is_audit_negative,
    resolve_mode,
    verify_candidate,
)


@dataclass
class SearchConfig:
    spec_id: str
    work_dir: Path
    cache_path: Path
    mode: VerifierMode = VerifierMode.AUTO
    warmup: int = 2
    trials: int = 7
    seed: int = 7
    plugins: tuple[AIStrategyPlugin, ...] = ()
    spec_root: Path | None = None
    run_reuse: bool = True
    threads: int | None = None

    def __post_init__(self) -> None:
        # F-106: relative --work-dir must not break live rattle paths.
        self.work_dir = Path(self.work_dir).resolve()
        self.cache_path = Path(self.cache_path).resolve()


@dataclass
class SearchOutcome:
    report: SearchReport
    reuse: tuple[ReuseRow, ...] = ()
    plugin_admitted: tuple[str, ...] = ()
    plugin_rejected: tuple[str, ...] = ()


def _provenance(mode: VerifierMode) -> str:
    return SIMULATED_CI_LABEL if mode is VerifierMode.DRY_RUN_CI else RATTLE_VERDICT_LABEL


def run_search(cfg: SearchConfig) -> SearchOutcome:
    verify_spec_integrity(cfg.spec_root)
    mode = resolve_mode(cfg.mode)
    provenance = _provenance(mode)
    meta = spec_metadata(cfg.spec_id)

    candidates: list[Candidate] = list(generate_candidates(cfg.spec_id))
    guard = SandboxGuard()
    plugin_admitted: list[str] = []
    plugin_rejected: list[str] = []
    for plugin in cfg.plugins:
        for prop in plugin.propose(meta):
            decision = guard.admit(prop, meta)
            if decision.admitted and decision.candidate is not None:
                candidates.append(decision.candidate)
                plugin_admitted.append(decision.candidate.metadata.candidate_id)
            else:
                plugin_rejected.append(
                    f"{prop.name}: {decision.rejection.reason if decision.rejection else 'rejected'}"
                )

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    threads = cfg.threads if cfg.threads is not None else default_thread_count()
    verified: list[VerifyResult] = []
    for cand in candidates:
        verified.append(
            verify_candidate(
                cand, cfg.work_dir, mode, spec_root=cfg.spec_root, threads=threads
            )
        )
    audit_negative_controls(verified, candidates)

    accepted = [v for v in verified if v.accepted]
    rejected = [v for v in verified if not v.accepted]
    cand_by_id = {c.metadata.candidate_id: c for c in candidates}
    neg_rejected = tuple(
        v.candidate_id
        for v in verified
        if (not v.accepted) and is_audit_negative(cand_by_id[v.candidate_id])
    )

    workloads = list(generate_search_workloads(cfg.spec_id))
    primary = workloads[0]
    benches = bench_verified(
        accepted,
        cfg.spec_id,
        primary,
        warmup=cfg.warmup,
        trials=cfg.trials,
        seed=cfg.seed,
        spec_root=cfg.spec_root,
    )
    native_row, native_cc = bench_native_baseline(
        cfg.spec_id,
        primary,
        cfg.work_dir,
        warmup=cfg.warmup,
        trials=cfg.trials,
        seed=cfg.seed,
        spec_root=cfg.spec_root,
    )
    benches = list(benches) + [native_row]
    winner = pick_winner(benches)
    cache_path = None
    if winner is not None:
        scalar = next((b for b in benches if b.candidate_id == "scalar_baseline"), None)
        speedup = (
            (scalar.stats.p50_ns / winner.stats.p50_ns)
            if scalar and winner.stats.p50_ns
            else 1.0
        )
        w_cand = cand_by_id[winner.candidate_id]
        put_winner(
            cfg.cache_path,
            winner,
            primary.signature,
            speedup_vs_scalar=speedup,
            strategy_family=w_cand.metadata.strategy_family.value,
            transform_tags=list(w_cand.metadata.transform_tags),
            provenance=provenance,
            spec_root=cfg.spec_root,
        )
        cache_path = str(cfg.cache_path)

    reuse: tuple[ReuseRow, ...] = ()
    if cfg.run_reuse and cache_path:
        reuse = tuple(
            evaluate_reuse(
                cfg.spec_id,
                cfg.cache_path,
                cfg.work_dir,
                mode=mode,
                provenance=provenance,
                warmup=max(1, cfg.warmup // 2),
                trials=max(3, cfg.trials // 2),
                spec_root=cfg.spec_root,
                extra_candidates=cand_by_id,
                verified_by_id={v.candidate_id: v for v in accepted},
            )
        )

    report = SearchReport(
        spec_id=cfg.spec_id,
        mode=mode,
        provenance=provenance,
        verified=tuple(accepted),
        rejected=tuple(rejected),
        negative_controls_rejected=neg_rejected,
        bench=tuple(benches),
        winner=winner,
        cache_path=cache_path,
        simulated=mode is VerifierMode.DRY_RUN_CI,
        native_compiler=native_cc.as_dict(),
    )
    return SearchOutcome(
        report=report,
        reuse=reuse,
        plugin_admitted=tuple(plugin_admitted),
        plugin_rejected=tuple(plugin_rejected),
    )
