from __future__ import annotations

from pathlib import Path

import pytest

from rattle_verified_search import SIMULATED_CI_LABEL, VERIFICATION_SCOPE_C_TWIN
from rattle_verified_search.candidates.generator import candidate_by_id, generate_candidates
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID
from rattle_verified_search.types import Candidate, VerifierMode
from rattle_verified_search.verifier.ast_check import check_rattle_ast, strip_rattle_comments
from rattle_verified_search.verifier.dry_run import DRY_RUN_LIMITATION
from rattle_verified_search.verifier.forbidden import scan_forbidden
from rattle_verified_search.verifier.gate import VerifierError, resolve_mode, verify_candidate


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
    assert res.verification_scope == VERIFICATION_SCOPE_C_TWIN
    assert res.rattle_verified is False
    assert res.theorem_ok is False
    assert res.verdict_ok is False


def test_unrolled_and_sr_and_simd_pass(work_dir: Path) -> None:
    for cid in ("unrolled_4x", "shift_add_strength_reduced", "unrolled_4x_branchless_v3", "fused_streaming"):
        cand = candidate_by_id(FILTERED_AFFINE_ID, cid)
        res = verify_candidate(cand, work_dir, VerifierMode.DRY_RUN_CI)
        assert res.accepted, f"{cid}: {res.reason}"
        assert res.verification_scope == VERIFICATION_SCOPE_C_TWIN
        assert res.rattle_verified is False


def test_nested_block_comment_hiding_ensures_is_rejected() -> None:
    """`/* /* inner */ <locked ensures> */` must be fully stripped so a
    naive first-`*/` comment stripper cannot leave the locked contract visible.
    """
    good = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline").rattle_kernel
    locked_ensures = """    ensures {
        (result ≡ length (specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now)))
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (length a.now))
    }"""
    assert locked_ensures in good
    nested = good.replace(
        locked_ensures,
        "    ensures { true ≡ true }\n    /* /* inner */\n" + locked_ensures + "\n    */",
    )
    # Depth-counting stripper removes the whole nested comment, including
    # the locked ensures that a naive first-`*/` stripper would leak.
    stripped = strip_rattle_comments(nested)
    assert "true ≡ true" in stripped
    assert locked_ensures not in stripped
    report = check_rattle_ast(nested, FILTERED_AFFINE_ID)
    assert not report.ok
    assert any("contract" in r or "weakened" in r or "ensures" in r for r in report.reasons)


def test_second_ensures_top_on_kernel_is_rejected() -> None:
    """F-100: a second `ensures { ⊤ }` on the kernel must be REJECTED."""
    good = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline").rattle_kernel
    locked_ensures = """    ensures {
        (result ≡ length (specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now)))
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (length a.now))
    }"""
    assert locked_ensures in good
    doubled = good.replace(
        locked_ensures,
        locked_ensures + "\n    ensures { ⊤ }",
    )
    report = check_rattle_ast(doubled, FILTERED_AFFINE_ID)
    assert not report.ok
    assert any("exactly one ensures" in r for r in report.reasons)


def test_duplicate_kernel_definitions_are_rejected() -> None:
    """A locked copy followed by a weakened copy of the kernel must be REJECTED."""
    good = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline").rattle_kernel
    locked_ensures = """    ensures {
        (result ≡ length (specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now)))
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (length a.now))
    }"""
    weak = good.replace(locked_ensures, "    ensures { true ≡ true }")
    dup = good + "\n" + weak
    report = check_rattle_ast(dup, FILTERED_AFFINE_ID)
    assert not report.ok
    assert any("duplicate kernel" in r for r in report.reasons)


def test_comment_hidden_ensures_is_rejected() -> None:
    """Replacing kernel `ensures` with `true ≡ true` and hiding the locked
    contract inside `/* ... */` must be REJECTED by the AST gate."""
    good = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline").rattle_kernel
    locked_ensures = """    ensures {
        (result ≡ length (specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now)))
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (length a.now))
    }"""
    assert locked_ensures in good
    hidden = good.replace(
        locked_ensures,
        "    ensures { true ≡ true }\n    /*\n" + locked_ensures + "\n    */",
    )
    report = check_rattle_ast(hidden, FILTERED_AFFINE_ID)
    assert not report.ok
    assert any("contract" in r or "weakened" in r or "ensures" in r for r in report.reasons)


def test_dry_run_rejects_buggy_rattle_even_when_c_twin_is_valid(work_dir: Path) -> None:
    cand = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline")
    locked_ensures = """    ensures {
        (result ≡ length (specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now)))
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (length a.now))
    }"""
    weak_rt = cand.rattle_kernel.replace(
        locked_ensures,
        "    ensures { true ≡ true }\n    /*\n" + locked_ensures + "\n    */",
    )
    bad = Candidate(
        metadata=cand.metadata,
        rattle_kernel=weak_rt,
        c_kernel=cand.c_kernel,
        helper_fns=cand.helper_fns,
        rattle_invariants=cand.rattle_invariants,
        rattle_proof=cand.rattle_proof,
        uses_simd_lib=cand.uses_simd_lib,
        processor=cand.processor,
    )
    res = verify_candidate(bad, work_dir, VerifierMode.DRY_RUN_CI)
    assert not res.accepted
    assert res.verification_scope == VERIFICATION_SCOPE_C_TWIN
    assert res.rattle_verified is False
    assert not res.ast_ok
    assert DRY_RUN_LIMITATION in res.reason
    assert "cannot reject Rattle body-semantics" in res.reason


def test_dry_run_limitation_is_on_every_result(work_dir: Path) -> None:
    cand = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline")
    res = verify_candidate(cand, work_dir, VerifierMode.DRY_RUN_CI)
    assert DRY_RUN_LIMITATION in res.reason
    assert "c_twin_only" in DRY_RUN_LIMITATION
    assert "cannot reject Rattle body-semantics bugs" in DRY_RUN_LIMITATION
