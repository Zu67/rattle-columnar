"""Typed CandidateProvider protocol and AIStrategyPlugin adapter."""

from __future__ import annotations

from typing import Protocol, Sequence

from rattle_verified_search.types import ProposedCandidate, SpecMetadata


class CandidateProvider(Protocol):
    """Externally proposed candidate source strings.

    Implementations must NOT attempt to modify spec or verifier files. All
    proposals are admitted only through SandboxGuard + the locked contract.
    """

    provider_id: str

    def propose(self, spec_meta: SpecMetadata) -> Sequence[ProposedCandidate]:
        ...


class AIStrategyPlugin:
    """Adapter that turns any CandidateProvider into a sandbox-gated plugin."""

    def __init__(self, provider: CandidateProvider) -> None:
        self.provider = provider

    @property
    def provider_id(self) -> str:
        return getattr(self.provider, "provider_id", self.provider.__class__.__name__)

    def propose(self, spec_meta: SpecMetadata) -> Sequence[ProposedCandidate]:
        return tuple(self.provider.propose(spec_meta))
