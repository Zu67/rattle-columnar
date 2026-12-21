from __future__ import annotations

from pathlib import Path

import pytest

from rattle_verified_search import SIMULATED_CI_LABEL
from rattle_verified_search.candidates.generator import candidate_by_id, generate_candidates
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID
from rattle_verified_search.types import VerifierMode
from rattle_verified_search.verifier.forbidden import scan_forbidden
from rattle_verified_search.verifier.gate import VerifierError, resolve_mode, verify_candidate
from rattle_verified_search.verifier.ast_check import check_rattle_ast


def test_forbidden_scanner_catches_shortcuts() -> None:
    src = 'fn f() { axiom foo; admit; unsafe { } } // --unproved\nextern "C" fn g() {}\n'
    hits = scan_forbidden(src)
    assert "axiom" in hits
    assert "admit" in hits
    assert "unsafe" in hits or "unproved_so_or_extern_c" in hits


def test_ast_requires_locked_contract() -> None:
    good = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline").rattle_kernel
    assert check_rattle_ast(good, FILTERED_AFFINE_ID).ok
    weakened = good.replace(
        "take result out.new ≡ specs.fused_expected_vals",
        "true ≡ true // weakened ",
    )
    report = check_rattle_ast(weakened, FILTERED_AFFINE_ID)
    assert not report.ok
    assert any("weakened" in r or "contract" in r for r in report.reasons)


def test_rattle_mode_refuses_to_fake_without_binary() -> None:
    from rattle_verified_search.verifier import gate as g

    real = g.find_rattle_bin
    g.find_rattle_bin = lambda: None  # type: ignore[method-assign]
    try:
        cand = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline")
        with pytest.raises(VerifierError, match="Refusing to fake proofs"):
            verify_candidate(cand, Path("/tmp"), VerifierMode.RATTLE)
    finally:
        g.find_rattle_bin = real  # type: ignore[method-assign]


def test_auto_falls_back_to_dry_run_when_missing() -> None:
    from rattle_verified_search.verifier import gate as g

    real = g.find_rattle_bin
    g.find_rattle_bin = lambda: None  # type: ignore[method-assign]
    try:
        assert resolve_mode(VerifierMode.AUTO) is VerifierMode.DRY_RUN_CI
    finally:
        g.find_rattle_bin = real  # type: ignore[method-assign]


def test_scalar_passes_dry_run(work_dir: Path) -> None:
    cand = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline")
    res = verify_candidate(cand, work_dir, VerifierMode.DRY_RUN_CI)
    assert res.accepted
    assert res.simulated
    assert res.provenance == SIMULATED_CI_LABEL
    assert res.ast_ok and res.differential_ok
    assert res.executable_sha256


def test_unrolled_and_sr_and_simd_pass(work_dir: Path) -> None:
    for cid in ("unrolled_4x", "shift_add_strength_reduced", "simd_avx2", "fused_streaming"):
        cand = candidate_by_id(FILTERED_AFFINE_ID, cid)
        res = verify_candidate(cand, work_dir, VerifierMode.DRY_RUN_CI)
        assert res.accepted, f"{cid}: {res.reason}"
