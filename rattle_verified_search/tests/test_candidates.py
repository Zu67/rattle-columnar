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
    v3 = next(
        c
        for c in generate_candidates(FILTERED_AFFINE_ID)
        if c.metadata.candidate_id == "unrolled_4x_branchless_v3"
    )
    avx512 = next(c for c in generate_candidates(FILTERED_AFFINE_ID) if c.metadata.candidate_id == "simd_avx512")
    assert v3.metadata.simd_isa is SimdIsa.NONE
    assert v3.metadata.strategy_family is StrategyFamily.UNROLLED
    assert avx512.metadata.simd_isa is SimdIsa.AVX512
    assert v3.processor == "x86-64-v3"
    assert "simd" not in v3.metadata.transform_tags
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


def test_scalar_baseline_is_not_byte_identical_to_fused() -> None:
    for spec_id in (FILTERED_AFFINE_ID, MASKED_REDUCTION_ID):
        cands = generate_candidates(spec_id)
        scalar = next(c for c in cands if c.metadata.candidate_id == "scalar_baseline")
        fused = next(c for c in cands if c.metadata.candidate_id == "fused_streaming")
        assert scalar.rattle_kernel != fused.rattle_kernel
        assert scalar.c_kernel != fused.c_kernel


def test_avx512_reduction_discloses_scalar_fallback() -> None:
    """masked_reduction simd_avx512 is a proved scalar-fallback wrapper.

    It calls v_mul_i64_checked and passes each lane product to step_reduce_prod,
    but step_reduce_prod binds and discards the product and returns the scalar
    step_reduce_row result. The test pins that reality and that the source
    documents it, instead of claiming SIMD lane products are accumulated.
    """
    c = next(
        x
        for x in generate_candidates(MASKED_REDUCTION_ID)
        if x.metadata.candidate_id == "simd_avx512"
    )
    assert 'let mul_ovf = rattle_simd_lib::v_mul_i64_checked' in c.rattle_kernel
    assert 'prods[0]' in c.rattle_kernel
    assert 'step_reduce_prod(' in c.rattle_kernel
    # The wrapper returns the scalar step result; the SIMD product is discarded.
    assert 'let p = step_reduce_row(a, b, a_valid, b_valid, flags, i, acc, ovf);' in c.rattle_kernel
    assert 'let _simd_prod = prod;' in c.rattle_kernel
    assert 'let _simd_mul_ovf = mul_o;' in c.rattle_kernel
    body = c.rattle_kernel.split('fn step_reduce_prod(', 1)[1]
    body = body[: body.index('\n}\n')]
    # Inside step_reduce_prod the SIMD lane product is never added to acc.
    assert 'overflowing_add(prod)' not in body
    assert 'overflowing_add(_simd_prod)' not in body
    assert body.split(') -> (i64, u8)', 1)[1].rstrip().endswith('\n    p')
    # Honest disclosure of the scalar fallback is present in the kernel source.
    assert 'Scalar fallback' in c.rattle_kernel
