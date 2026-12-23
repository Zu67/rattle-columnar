"""SandboxGuard: the only door from plugin source strings into the candidate pool.

Rejects spec/verifier mutation, axiom/admit/unsafe, contract-wrapper bypass,
and filesystem / process escape hatches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rattle_verified_search.candidates.generator import _affine_rattle, _c_affine, _c_reduce, _reduce_rattle
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import (
    Candidate,
    CandidateMetadata,
    ProposedCandidate,
    SandboxRejection,
    SimdIsa,
    SpecMetadata,
    StrategyFamily,
)
from rattle_verified_search.verifier.ast_check import check_rattle_ast, contract_embedded
from rattle_verified_search.verifier.forbidden import scan_forbidden

_ESCAPE = re.compile(
    r"(?is)("
    r"std::fs|std::os|std::process::Command|include_str!|include_bytes!|"
    r"spec_lock|acceptance\.json|harness\.rt|invariants\.antt|"
    r"rattle_verified_search/spec|/spec/|verifier/gate|"
    r"write_spec_lock|ensures\s*\{\s*true\s*\}|"
    r"drop\s+ensures|bypass|unproved"
    r")"
)


@dataclass(frozen=True)
class SandboxDecision:
    candidate: Candidate | None
    rejection: SandboxRejection | None

    @property
    def admitted(self) -> bool:
        return self.candidate is not None


class SandboxGuard:
    def admit(self, proposed: ProposedCandidate, spec_meta: SpecMetadata) -> SandboxDecision:
        src = proposed.rattle_source
        hits = scan_forbidden(src)
        if hits:
            return SandboxDecision(
                None,
                SandboxRejection(
                    reason=f"forbidden proof shortcut {hits}",
                    rule="no_axiom_admit_unsafe_unproved",
                    excerpt=hits[0],
                ),
            )
        esc = _ESCAPE.search(src)
        if esc:
            return SandboxDecision(
                None,
                SandboxRejection(
                    reason=f"attempt to touch spec/verifier or escape sandbox: {esc.group(1)}",
                    rule="immutable_spec_wall",
                    excerpt=esc.group(1)[:80],
                ),
            )
        if not contract_embedded(src, spec_meta.spec_id):
            return SandboxDecision(
                None,
                SandboxRejection(
                    reason="proposal does not embed the locked requires/ensures contract",
                    rule="locked_contract_wrapper",
                ),
            )
        ast = check_rattle_ast(src, spec_meta.spec_id)
        if not ast.ok:
            return SandboxDecision(
                None,
                SandboxRejection(
                    reason="AST/contract check failed: " + "; ".join(ast.reasons),
                    rule="rattle_ast",
                ),
            )
        c_src = proposed.c_source
        if c_src is None:
            return SandboxDecision(
                None,
                SandboxRejection(
                    reason="plugin must supply a C kernel for dry-run differential",
                    rule="c_kernel_required",
                ),
            )
        if scan_forbidden(c_src):
            return SandboxDecision(
                None,
                SandboxRejection(reason="forbidden token in C kernel", rule="c_forbidden"),
            )
        meta = CandidateMetadata(
            candidate_id=f"ai_{proposed.name}",
            spec_id=spec_meta.spec_id,
            strategy_family=StrategyFamily.AI_PROPOSED,
            transform_tags=proposed.transform_tags + ("ai_plugin",),
            tile_size=proposed.tile_size,
            simd_isa=proposed.simd_isa,
            expected_valid=True,
            notes=proposed.notes,
        )
        return SandboxDecision(
            Candidate(metadata=meta, rattle_kernel=src, c_kernel=c_src),
            None,
        )


def wrap_kernel_body(spec_id: str, body_rt: str, body_c: str) -> tuple[str, str]:
    """Helper for honest plugins: wrap a body in the locked contract."""
    if spec_id == FILTERED_AFFINE_ID:
        return _affine_rattle(body_rt), _c_affine(body_c)
    if spec_id == MASKED_REDUCTION_ID:
        return _reduce_rattle(body_rt), _c_reduce(body_c)
    raise KeyError(spec_id)
