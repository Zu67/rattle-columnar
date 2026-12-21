from __future__ import annotations

from pathlib import Path

from rattle_verified_search import SIMULATED_CI_LABEL
from rattle_verified_search.orchestrator import SearchConfig, run_search
from rattle_verified_search.plugins.mock_ai import MockAIProvider
from rattle_verified_search.plugins.protocol import AIStrategyPlugin
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import VerifierMode


def test_search_affine_dry_run(work_dir: Path) -> None:
    out = run_search(
        SearchConfig(
            spec_id=FILTERED_AFFINE_ID,
            work_dir=work_dir,
            cache_path=work_dir / "cache.json",
            mode=VerifierMode.DRY_RUN_CI,
            warmup=1,
            trials=3,
            seed=4,
            plugins=(AIStrategyPlugin(MockAIProvider()),),
            run_reuse=True,
        )
    )
    r = out.report
    assert r.simulated and r.provenance == SIMULATED_CI_LABEL
    assert r.winner is not None
    assert r.winner.parity_ok
    assert "scalar_baseline" in [b.candidate_id for b in r.bench]
    assert set(r.negative_controls_rejected) >= {
        "neg_wrong_predicate",
        "neg_off_by_one",
        "neg_broken_null_or_overflow",
    }
    assert any(x.startswith("ai_") and "fused_strength_reduced" in x for x in out.plugin_admitted)
    assert out.plugin_rejected
    assert any(row.cache_hit and row.parity_ok for row in out.reuse)


def test_search_reduce_dry_run(work_dir: Path) -> None:
    out = run_search(
        SearchConfig(
            spec_id=MASKED_REDUCTION_ID,
            work_dir=work_dir,
            cache_path=work_dir / "cache.json",
            mode=VerifierMode.DRY_RUN_CI,
            warmup=1,
            trials=3,
            seed=5,
            run_reuse=False,
        )
    )
    assert out.report.winner is not None
    assert out.report.winner.parity_ok
    assert len(out.report.negative_controls_rejected) == 3
