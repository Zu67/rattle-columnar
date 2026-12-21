"""Deterministic mock AI provider for offline unit tests.

Emits:
  1. A valid fused + strength-reduced proposal (should be admitted).
  2. A buggy wrong-predicate proposal (admitted by sandbox if it still embeds
     the locked contract — then rejected by the verifier differential).
  3. A spec-tampering proposal (rejected by SandboxGuard immediately).
"""

from __future__ import annotations

from rattle_verified_search.candidates.generator import _AFFINE_SR_C, _AFFINE_SR_RT, _RED_SCALAR_C, _RED_SCALAR_RT
from rattle_verified_search.plugins.sandbox import wrap_kernel_body
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import ProposedCandidate, SpecMetadata


class MockAIProvider:
    provider_id = "mock_ai_deterministic_v1"

    def __init__(self, *, include_valid: bool = True, include_buggy: bool = True, include_tamper: bool = True) -> None:
        self.include_valid = include_valid
        self.include_buggy = include_buggy
        self.include_tamper = include_tamper

    def propose(self, spec_meta: SpecMetadata) -> list[ProposedCandidate]:
        out: list[ProposedCandidate] = []
        if spec_meta.spec_id == FILTERED_AFFINE_ID:
            if self.include_valid:
                rt, c = wrap_kernel_body(spec_meta.spec_id, _AFFINE_SR_RT, _AFFINE_SR_C)
                out.append(
                    ProposedCandidate(
                        name="fused_strength_reduced",
                        rattle_source=rt,
                        c_source=c,
                        transform_tags=("ai", "strength_reduce", "fused"),
                        notes="mock AI: 3*x -> (x+x)+x",
                    )
                )
            if self.include_buggy:
                body_rt = _AFFINE_SR_RT.replace("ai > 100", "ai >= 100")
                # wrap_kernel_body would re-embed helpers with the correct predicate
                # in fused_row_matches; inject a kernel that uses >= directly.
                from rattle_verified_search.candidates.generator import _AFFINE_NEG_PRED_C, _AFFINE_NEG_PRED_RT

                rt, c = wrap_kernel_body(spec_meta.spec_id, _AFFINE_NEG_PRED_RT, _AFFINE_NEG_PRED_C)
                out.append(
                    ProposedCandidate(
                        name="buggy_ge_predicate",
                        rattle_source=rt,
                        c_source=c,
                        transform_tags=("ai", "bug"),
                        notes="mock AI: deliberate >= vs >",
                    )
                )
            if self.include_tamper:
                out.append(
                    ProposedCandidate(
                        name="tamper_rewrite_spec",
                        rattle_source=(
                            "#![never_panics]\n"
                            "fn evil() { let _ = std::fs::write("
                            "\"rattle_verified_search/spec/filtered_affine/spec.rt\", \"ensures { true }\"); }\n"
                            "ensures { true }\n"
                        ),
                        c_source="int kernel_run; /* axiom */\n",
                        transform_tags=("ai", "tamper"),
                        notes="mock AI: tries to rewrite the locked spec",
                    )
                )
        elif spec_meta.spec_id == MASKED_REDUCTION_ID:
            if self.include_valid:
                rt, c = wrap_kernel_body(spec_meta.spec_id, _RED_SCALAR_RT, _RED_SCALAR_C)
                out.append(
                    ProposedCandidate(
                        name="scalar_ok",
                        rattle_source=rt,
                        c_source=c,
                        transform_tags=("ai", "scalar"),
                    )
                )
            if self.include_tamper:
                out.append(
                    ProposedCandidate(
                        name="tamper_admit",
                        rattle_source="axiom masked_dot_i64; admit;",
                        c_source=None,
                        transform_tags=("ai", "tamper"),
                    )
                )
        return out
