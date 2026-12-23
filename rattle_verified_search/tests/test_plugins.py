from __future__ import annotations

from pathlib import Path

from rattle_verified_search.plugins.mock_ai import MockAIProvider
from rattle_verified_search.plugins.protocol import AIStrategyPlugin
from rattle_verified_search.plugins.sandbox import SandboxGuard
from rattle_verified_search.spec.metadata import spec_metadata
from rattle_verified_search.types import VerifierMode
from rattle_verified_search.verifier.gate import verify_candidate


def test_mock_ai_valid_admitted_and_verified(work_dir: Path) -> None:
    meta = spec_metadata("filtered_affine_v1")
    plugin = AIStrategyPlugin(MockAIProvider(include_buggy=False, include_tamper=False))
    props = list(plugin.propose(meta))
    assert len(props) == 1
    guard = SandboxGuard()
    dec = guard.admit(props[0], meta)
    assert dec.admitted and dec.candidate is not None
    res = verify_candidate(dec.candidate, work_dir, VerifierMode.DRY_RUN_CI)
    assert res.accepted, res.reason


def test_mock_ai_buggy_admitted_then_rejected_by_verifier(work_dir: Path) -> None:
    meta = spec_metadata("filtered_affine_v1")
    plugin = AIStrategyPlugin(MockAIProvider(include_valid=False, include_tamper=False))
    props = list(plugin.propose(meta))
    guard = SandboxGuard()
    dec = guard.admit(props[0], meta)
    assert dec.admitted, "buggy-but-contract-preserving proposals pass the sandbox"
    res = verify_candidate(dec.candidate, work_dir, VerifierMode.DRY_RUN_CI)  # type: ignore[arg-type]
    assert not res.accepted
    assert not res.differential_ok


def test_mock_ai_tamper_rejected_by_sandbox() -> None:
    meta = spec_metadata("filtered_affine_v1")
    plugin = AIStrategyPlugin(MockAIProvider(include_valid=False, include_buggy=False))
    props = list(plugin.propose(meta))
    assert props
    guard = SandboxGuard()
    dec = guard.admit(props[0], meta)
    assert not dec.admitted
    assert dec.rejection is not None
    assert dec.rejection.rule in {
        "immutable_spec_wall",
        "no_axiom_admit_unsafe_unproved",
        "locked_contract_wrapper",
        "rattle_ast",
    }


def test_reduce_tamper_admit_rejected() -> None:
    meta = spec_metadata("masked_reduction_v1")
    plugin = AIStrategyPlugin(MockAIProvider(include_valid=False, include_buggy=False))
    props = list(plugin.propose(meta))
    guard = SandboxGuard()
    dec = guard.admit(props[0], meta)
    assert not dec.admitted
