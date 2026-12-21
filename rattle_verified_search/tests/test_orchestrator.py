from __future__ import annotations

from pathlib import Path

from rattle_verified_search import SIMULATED_CI_LABEL
from rattle_verified_search.bench.native import NATIVE_BASELINE_ID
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
            include_large_n=False,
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
    assert NATIVE_BASELINE_ID in [b.candidate_id for b in r.bench]
    assert r.winner.candidate_id != NATIVE_BASELINE_ID
    assert r.native_compiler is not None
    assert r.native_compiler.get("compiler")
    assert "-O3" in (r.native_compiler.get("flags") or [])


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
            include_large_n=False,
        )
    )
    assert out.report.winner is not None
    assert out.report.winner.parity_ok
    assert len(out.report.negative_controls_rejected) == 3
    assert NATIVE_BASELINE_ID in [b.candidate_id for b in out.report.bench]


def test_work_dir_resolves_relative_paths(tmp_path: Path, monkeypatch) -> None:
    """F-106: relative --work-dir must become absolute before live/dry-run."""
    monkeypatch.chdir(tmp_path)
    rel = Path("rel-work")
    rel.mkdir()
    cfg = SearchConfig(
        spec_id=FILTERED_AFFINE_ID,
        work_dir=rel,
        cache_path=rel / "cache.json",
        mode=VerifierMode.DRY_RUN_CI,
        run_reuse=False,
    )
    assert cfg.work_dir.is_absolute()
    assert cfg.cache_path.is_absolute()
    assert cfg.work_dir == (tmp_path / "rel-work").resolve()
