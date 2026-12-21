"""F-104: live `rattle theorem` + `rattle verdict -O3` smoke on scalar_baseline."""

from __future__ import annotations

from pathlib import Path

import pytest

from rattle_verified_search.candidates.generator import candidate_by_id
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID
from rattle_verified_search.types import VerifierMode
from rattle_verified_search.verifier.gate import find_rattle_bin, verify_candidate

RATTLE = find_rattle_bin()


@pytest.mark.skipif(RATTLE is None, reason="rattle binary not present on disk")
def test_live_rattle_theorem_and_verdict_scalar_baseline(work_dir: Path) -> None:
    cand = candidate_by_id(FILTERED_AFFINE_ID, "scalar_baseline")
    res = verify_candidate(cand, work_dir, VerifierMode.RATTLE)
    assert res.accepted, res.reason
    assert res.theorem_ok
    assert res.verdict_ok
    assert res.oracle_parity_ok
    assert res.rattle_verified
    assert not res.simulated
