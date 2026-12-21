from __future__ import annotations

from rattle_verified_search.candidates.generator import (
    NEGATIVE_STRATEGIES,
    POSITIVE_STRATEGIES,
    generate_candidates,
)
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import SimdIsa, StrategyFamily
from rattle_verified_search.verifier.ast_check import contract_embedded


def test_pool_complete_for_both_specs() -> None:
    for spec_id in (FILTERED_AFFINE_ID, MASKED_REDUCTION_ID):
        cands = generate_candidates(spec_id)
        ids = [c.metadata.candidate_id for c in cands]
        assert ids == list(POSITIVE_STRATEGIES) + list(NEGATIVE_STRATEGIES)
        assert len(cands) == 13


def test_metadata_fields_and_expected_valid() -> None:
    for c in generate_candidates(FILTERED_AFFINE_ID):
        m = c.metadata
        assert m.spec_id == FILTERED_AFFINE_ID
        assert m.transform_tags
        assert isinstance(m.simd_isa, SimdIsa)
        assert m.strategy_family is not None
        if m.candidate_id.startswith("neg_"):
            assert m.expected_valid is False
            assert m.strategy_family is StrategyFamily.NEGATIVE_CONTROL
        else:
            assert m.expected_valid is True
    avx2 = next(c for c in generate_candidates(FILTERED_AFFINE_ID) if c.metadata.candidate_id == "simd_avx2")
    avx512 = next(c for c in generate_candidates(FILTERED_AFFINE_ID) if c.metadata.candidate_id == "simd_avx512")
    assert avx2.metadata.simd_isa is SimdIsa.AVX2
    assert avx512.metadata.simd_isa is SimdIsa.AVX512
    assert avx2.processor == "x86-64-v3"
    assert avx512.uses_simd_lib and "rattle_simd_lib::v_cmp_gt_i64" in avx512.rattle_kernel
    small = next(c for c in generate_candidates(FILTERED_AFFINE_ID) if c.metadata.candidate_id == "tiled_l2_small")
    large = next(c for c in generate_candidates(FILTERED_AFFINE_ID) if c.metadata.candidate_id == "tiled_l2_large")
    assert small.metadata.tile_size == 256
    assert large.metadata.tile_size == 2048


def test_every_candidate_embeds_locked_contract() -> None:
    for spec_id in (FILTERED_AFFINE_ID, MASKED_REDUCTION_ID):
        for c in generate_candidates(spec_id):
            assert contract_embedded(c.rattle_kernel, spec_id)
            assert "kernel_run" in c.c_kernel
            assert "unsafe" not in c.rattle_kernel
            assert "--unproved" not in c.rattle_kernel
            assert "axiom" not in c.rattle_kernel
            assert "admit" not in c.rattle_kernel


def test_strength_reduction_uses_shift_add_identity() -> None:
    c = next(
        x
        for x in generate_candidates(FILTERED_AFFINE_ID)
        if x.metadata.candidate_id == "shift_add_strength_reduced"
    )
    assert "checked_mul3_add_sr" in c.c_kernel
    assert "overflowing_add(ai)" in c.rattle_kernel
