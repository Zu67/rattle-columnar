from __future__ import annotations

from pathlib import Path

import pytest

from rattle_verified_search.candidates.generator import NEGATIVE_STRATEGIES, generate_candidates
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import VerifierMode
from rattle_verified_search.verifier.gate import (
    VerifierError,
    audit_negative_controls,
    audit_scalar_baseline,
    verify_candidate,
)


@pytest.mark.parametrize("spec_id", [FILTERED_AFFINE_ID, MASKED_REDUCTION_ID])
@pytest.mark.parametrize("cid", list(NEGATIVE_STRATEGIES))
def test_negative_controls_are_rejected(spec_id: str, cid: str, work_dir: Path) -> None:
    cand = next(c for c in generate_candidates(spec_id) if c.metadata.candidate_id == cid)
    res = verify_candidate(cand, work_dir, VerifierMode.DRY_RUN_CI)
    assert not res.accepted
    assert not res.differential_ok
    assert "negative" in res.reason or "AUDIT" in res.reason or "diff" in res.reason


def test_audit_fails_if_negative_slips_through(work_dir: Path) -> None:
    from rattle_verified_search.types import VerifyResult

    cands = generate_candidates(FILTERED_AFFINE_ID)
    fake = VerifyResult(
        candidate_id="neg_wrong_predicate",
        accepted=True,
        mode=VerifierMode.DRY_RUN_CI,
        provenance="SIMULATED_CI_ONLY",
        reason="should not happen",
        differential_ok=True,
        ast_ok=True,
        simulated=True,
    )
    with pytest.raises(VerifierError, match="AUDIT FAILED"):
        audit_negative_controls([fake], cands)


def test_unproved_scalar_baseline_is_hard_audit_failure() -> None:
    from rattle_verified_search.types import VerifyResult

    fake = VerifyResult(
        candidate_id="scalar_baseline",
        accepted=False,
        mode=VerifierMode.RATTLE,
        provenance="RATTLE_VERDICT",
        reason="rattle theorem failed: missing field(s) loop-i-2",
        theorem_ok=False,
        simulated=False,
    )
    with pytest.raises(VerifierError, match="scalar_baseline"):
        audit_scalar_baseline([fake], mode=VerifierMode.RATTLE)


def test_audit_fails_if_buggy_plugin_slips_through() -> None:
    from rattle_verified_search.plugins.sandbox import SandboxGuard
    from rattle_verified_search.plugins.mock_ai import MockAIProvider
    from rattle_verified_search.spec.metadata import spec_metadata
    from rattle_verified_search.types import VerifyResult

    meta = spec_metadata(FILTERED_AFFINE_ID)
    plugin = MockAIProvider(include_valid=False, include_tamper=False)
    prop = plugin.propose(meta)[0]
    dec = SandboxGuard().admit(prop, meta)
    assert dec.admitted and dec.candidate is not None
    fake = VerifyResult(
        candidate_id=dec.candidate.metadata.candidate_id,
        accepted=True,
        mode=VerifierMode.DRY_RUN_CI,
        provenance="SIMULATED_CI_ONLY",
        reason="should not happen",
        differential_ok=True,
        ast_ok=True,
        simulated=True,
    )
    with pytest.raises(VerifierError, match="AUDIT FAILED"):
        audit_negative_controls([fake], [dec.candidate])
