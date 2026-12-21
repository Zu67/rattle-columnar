"""Deterministic candidate generator.

Only consumes SpecMetadata (constants + ids). Never opens spec source for write,
never rewrites acceptance criteria, never injects axiom/admit/unsafe/--unproved.
"""

from __future__ import annotations

from rattle_verified_search.candidates.c_common import C_PREAMBLE
from rattle_verified_search.candidates.rattle_strategies import (
    AFFINE_AVX512_BODY_RT,
    AFFINE_AVX512_HELPER_RT,
    AFFINE_AVX512_INV,
    AFFINE_AVX512_PROOF,
    AFFINE_STEP_BRANCHLESS_HELPER_RT,
    AFFINE_STEP_HELPER_RT,
    AFFINE_STEP_PROOF,
    AFFINE_TILE_HELPER_RT,
    AFFINE_TILED_INV,
    AFFINE_TILED_PROOF,
    AFFINE_UNFUSED_BODY_RT,
    AFFINE_UNFUSED_HELPERS_RT,
    AFFINE_UNFUSED_INV,
    AFFINE_UNFUSED_PROOF,
    AFFINE_UNROLL4_BODY_RT,
    REDUCE_AVX512_BODY_RT,
    REDUCE_AVX512_HELPER_RT,
    REDUCE_AVX512_INV,
    REDUCE_AVX512_PROOF,
    REDUCE_STEP_BRANCHLESS_HELPER_RT,
    REDUCE_STEP_HELPER_RT,
    REDUCE_STEP_PROOF,
    REDUCE_TILE_HELPER_RT,
    REDUCE_TILED_INV,
    REDUCE_TILED_PROOF,
    REDUCE_UNROLL4_BODY_RT,
    affine_tiled_body_rt,
    reduce_tiled_body_rt,
)
from rattle_verified_search.candidates.contracts import (
    AFFINE_HELPERS_RT,
    AFFINE_KERNEL_HEADER,
    CRATE_PRELUDE,
    REDUCE_HELPERS_RT,
    REDUCE_KERNEL_HEADER,
)
from rattle_verified_search.spec.metadata import (
    FILTERED_AFFINE_ID,
    MASKED_REDUCTION_ID,
    spec_metadata,
)
from rattle_verified_search.types import (
    Candidate,
    CandidateMetadata,
    SimdIsa,
    SpecMetadata,
    StrategyFamily,
)

POSITIVE_STRATEGIES = (
    "scalar_baseline",
    "unrolled_4x",
    "branchless_select",
    "shift_add_strength_reduced",
    "tiled_l2_small",
    "tiled_l2_large",
    "fused_streaming",
    "unfused_materialized",
    "unrolled_4x_branchless_v3",
    "simd_avx512",
)

NEGATIVE_STRATEGIES = (
    "neg_wrong_predicate",
    "neg_off_by_one",
    "neg_broken_null_or_overflow",
)

TILE_SMALL = 256
TILE_LARGE = 2048


def _rt_fn(header: str, body: str) -> str:
    return header.rstrip() + "\n{\n" + body + "\n}\n"


def _affine_rattle(body: str, extra_helpers: str = "") -> str:
    return (
        CRATE_PRELUDE
        + AFFINE_HELPERS_RT
        + extra_helpers
        + "\n"
        + _rt_fn(AFFINE_KERNEL_HEADER, body)
    )


def _reduce_rattle(body: str, extra_helpers: str = "") -> str:
    return (
        CRATE_PRELUDE
        + REDUCE_HELPERS_RT
        + extra_helpers
        + "\n"
        + _rt_fn(REDUCE_KERNEL_HEADER, body)
    )


def _c_affine(body: str) -> str:
    return (
        C_PREAMBLE
        + """
size_t kernel_run(const int64_t *a, const int64_t *b, const int64_t *c,
                  const uint8_t *b_valid, int64_t *out, uint8_t *out_valid,
                  size_t n)
{
"""
        + body
        + "\n}\n"
    )


def _c_reduce(body: str) -> str:
    return (
        C_PREAMBLE
        + """
int kernel_run(const int64_t *a, const int64_t *b,
               const uint8_t *a_valid, const uint8_t *b_valid,
               const uint8_t *flags, size_t n, int64_t *acc_out)
{
"""
        + body
        + "\n}\n"
    )


def _md(
    spec_id: str,
    cid: str,
    family: StrategyFamily,
    tags: tuple[str, ...],
    *,
    tile: int | None = None,
    isa: SimdIsa = SimdIsa.NONE,
    valid: bool = True,
    notes: str = "",
) -> CandidateMetadata:
    return CandidateMetadata(
        candidate_id=cid,
        spec_id=spec_id,
        strategy_family=family,
        transform_tags=tags,
        tile_size=tile,
        simd_isa=isa,
        expected_valid=valid,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Filtered affine bodies
# ---------------------------------------------------------------------------

_AFFINE_SCALAR_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        let ai = a[i];
        let ci = c[i];
        if fused_row_matches(ai, ci, b_valid, i) {
            let pair = checked_mul3_add_i64(ai, b[i]);
            out[written] = pair.0;
            out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
            written = written + 1;
        }
        i = i + 1;
    }
    written"""

_AFFINE_SCALAR_C = """\
    size_t written = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int64_t ci = c[i];
        if (ai > 100 && ci < 500 && bitmap_valid(b_valid, i)) {
            int64_t val;
            int ov = checked_mul3_add(ai, b[i], &val);
            out[written] = val;
            out_valid[written] = (uint8_t)(ov ? 0 : 1);
            written++;
        }
    }
    return written;"""


# Two-stage baseline: materialize the predicate, then compact-project.
# Distinct from fused_streaming's single-pass filter+project.
_AFFINE_TWOSTAGE_RT = """\
    let n = a.len();
    let mut i: usize = 0;
    while i < n {
        let m = fused_row_matches(a[i], c[i], b_valid, i);
        out_valid[i] = if m { 1u8 } else { 0u8 };
        i = i + 1;
    }
    let mut written: usize = 0;
    i = 0;
    while i < n {
        if out_valid[i] == 1u8 {
            let pair = checked_mul3_add_i64(a[i], b[i]);
            out[written] = pair.0;
            out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
            written = written + 1;
        }
        i = i + 1;
    }
    written"""

_AFFINE_TWOSTAGE_C = """\
    size_t nbytes = (n + 7u) / 8u;
    uint8_t *pred = (uint8_t *)calloc(nbytes ? nbytes : 1, 1);
    if (!pred) return 0;
    for (size_t i = 0; i < n; i++) {
        if (a[i] > 100 && c[i] < 500 && bitmap_valid(b_valid, i)) {
            pred[i >> 3] = (uint8_t)(pred[i >> 3] | (uint8_t)(1u << (i & 7u)));
        }
    }
    size_t written = 0;
    for (size_t i = 0; i < n; i++) {
        if (pred[i >> 3] & (uint8_t)(1u << (i & 7u))) {
            int64_t val; int ov = checked_mul3_add(a[i], b[i], &val);
            out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
        }
    }
    free(pred);
    return written;"""

_AFFINE_UNROLL_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        if i + 4 <= n {
            let mut k: usize = 0;
            while k < 4 {
                let idx = i + k;
                let ai = a[idx];
                let ci = c[idx];
                if fused_row_matches(ai, ci, b_valid, idx) {
                    let pair = checked_mul3_add_i64(ai, b[idx]);
                    out[written] = pair.0;
                    out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
                    written = written + 1;
                }
                k = k + 1;
            }
            i = i + 4;
        } else {
            let ai = a[i];
            let ci = c[i];
            if fused_row_matches(ai, ci, b_valid, i) {
                let pair = checked_mul3_add_i64(ai, b[i]);
                out[written] = pair.0;
                out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
                written = written + 1;
            }
            i = i + 1;
        }
    }
    written"""

_AFFINE_UNROLL_C = """\
    size_t written = 0;
    size_t i = 0;
    size_t n4 = n & ~(size_t)3;
    for (; i < n4; i += 4) {
        for (int k = 0; k < 4; k++) {
            size_t idx = i + (size_t)k;
            int64_t ai = a[idx];
            if (ai > 100 && c[idx] < 500 && bitmap_valid(b_valid, idx)) {
                int64_t val; int ov = checked_mul3_add(ai, b[idx], &val);
                out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
            }
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (ai > 100 && c[i] < 500 && bitmap_valid(b_valid, i)) {
            int64_t val; int ov = checked_mul3_add(ai, b[i], &val);
            out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
        }
    }
    return written;"""

_AFFINE_BRANCHLESS_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        let ai = a[i];
        let ci = c[i];
        let m = fused_row_matches(ai, ci, b_valid, i);
        let pair = checked_mul3_add_i64(ai, b[i]);
        out[written] = pair.0;
        out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
        if m {
            written = written + 1;
        }
        i = i + 1;
    }
    written"""

_AFFINE_BRANCHLESS_C = """\
    size_t written = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int m = (ai > 100) & (c[i] < 500) & bitmap_valid(b_valid, i);
        int64_t val; int ov = checked_mul3_add(ai, b[i], &val);
        out[written] = val;
        out_valid[written] = (uint8_t)(ov ? 0 : 1);
        written += (size_t)m;
    }
    return written;"""

_AFFINE_SR_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        let ai = a[i];
        let ci = c[i];
        if fused_row_matches(ai, ci, b_valid, i) {
            let pair = checked_mul3_add_sr_i64(ai, b[i]);
            out[written] = pair.0;
            out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
            written = written + 1;
        }
        i = i + 1;
    }
    written"""

_AFFINE_SR_C = """\
    size_t written = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        if (ai > 100 && c[i] < 500 && bitmap_valid(b_valid, i)) {
            int64_t val; int ov = checked_mul3_add_sr(ai, b[i], &val);
            out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
        }
    }
    return written;"""


def _affine_tiled_rt(tile: int) -> str:
    return f"""\
    let n = a.len();
    let mut written: usize = 0;
    let mut base: usize = 0;
    while base < n {{
        let mut end = base + {tile};
        if end > n {{ end = n; }}
        let mut i = base;
        while i < end {{
            let ai = a[i];
            let ci = c[i];
            if fused_row_matches(ai, ci, b_valid, i) {{
                let pair = checked_mul3_add_i64(ai, b[i]);
                out[written] = pair.0;
                out_valid[written] = if pair.1 {{ 0u8 }} else {{ 1u8 }};
                written = written + 1;
            }}
            i = i + 1;
        }}
        base = end;
    }}
    written"""


def _affine_tiled_c(tile: int) -> str:
    return f"""\
    size_t written = 0;
    for (size_t base = 0; base < n; base += {tile}) {{
        size_t end = base + {tile}; if (end > n) end = n;
        for (size_t i = base; i < end; i++) {{
            int64_t ai = a[i];
            if (ai > 100 && c[i] < 500 && bitmap_valid(b_valid, i)) {{
                int64_t val; int ov = checked_mul3_add(ai, b[i], &val);
                out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
            }}
        }}
    }}
    return written;"""


_AFFINE_UNFUSED_RT = """\
    let n = a.len();
    let mut i: usize = 0;
    while i < n {
        let m = fused_row_matches(a[i], c[i], b_valid, i);
        out_valid[i] = if m { 1u8 } else { 0u8 };
        i = i + 1;
    }
    let mut written: usize = 0;
    i = 0;
    while i < n {
        if out_valid[i] == 1u8 {
            let pair = checked_mul3_add_i64(a[i], b[i]);
            out[written] = pair.0;
            out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
            written = written + 1;
        }
        i = i + 1;
    }
    written"""

_AFFINE_UNFUSED_C = """\
    uint8_t *pred = (uint8_t *)malloc(n ? n : 1);
    if (!pred) return 0;
    for (size_t i = 0; i < n; i++) {
        pred[i] = (uint8_t)((a[i] > 100 && c[i] < 500 && bitmap_valid(b_valid, i)) ? 1 : 0);
    }
    size_t written = 0;
    for (size_t i = 0; i < n; i++) {
        if (pred[i]) {
            int64_t val; int ov = checked_mul3_add(a[i], b[i], &val);
            out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
        }
    }
    free(pred);
    return written;"""

_AFFINE_UNROLL4_BRANCHLESS_C = """\
    size_t written = 0;
    size_t i = 0;
    size_t n4 = n & ~(size_t)3;
    for (; i < n4; i += 4) {
        for (int k = 0; k < 4; k++) {
            size_t idx = i + (size_t)k;
            int64_t ai = a[idx];
            int m = (ai > 100) & (c[idx] < 500) & bitmap_valid(b_valid, idx);
            int64_t val; int ov = checked_mul3_add(ai, b[idx], &val);
            out[written] = val;
            out_valid[written] = (uint8_t)(ov ? 0 : 1);
            written += (size_t)m;
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        int m = (ai > 100) & (c[i] < 500) & bitmap_valid(b_valid, i);
        int64_t val; int ov = checked_mul3_add(ai, b[i], &val);
        out[written] = val;
        out_valid[written] = (uint8_t)(ov ? 0 : 1);
        written += (size_t)m;
    }
    return written;"""

_AFFINE_AVX512_C = r"""
    size_t written = 0;
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512i v100 = _mm512_set1_epi64(100);
    const __m512i v500 = _mm512_set1_epi64(500);
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vc = _mm512_loadu_si512((const void *)(c + i));
        __mmask8 gt = _mm512_cmpgt_epi64_mask(va, v100);
        __mmask8 lt = _mm512_cmplt_epi64_mask(vc, v500);
        __mmask8 vm = (__mmask8)b_valid[i >> 3];
        __mmask8 mask = (__mmask8)(gt & lt & vm);
        while (mask) {
            unsigned bit = (unsigned)__builtin_ctz((unsigned)mask);
            int64_t val; int ov = checked_mul3_add(a[i + bit], b[i + bit], &val);
            out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
            mask = (__mmask8)(mask & (mask - 1u));
        }
    }
#endif
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (ai > 100 && c[i] < 500 && bitmap_valid(b_valid, i)) {
            int64_t val; int ov = checked_mul3_add(ai, b[i], &val);
            out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
        }
    }
    return written;"""

# 8-lane unrolled Rattle matching rattle_simd_lib tile width; asm fn for live rattle.
_AFFINE_SIMD_ASM_AVX512 = r'''
ghost { from RattleAssembly.Mnemonics use and, at, imm, k1, k2, kmovq, kandq, machine_code, rax, rdi, rdx, ret, rsi, vmovdqu64, vpcmpltq, vzeroupper, zmm0, zmm1, zmm20, zmm21, vpbroadcastq, mov };

#[total]
#[never_panics]
asm fn pred8_avx512(a8: &[i64; 8], c8: &[i64; 8], bv_byte: u8) -> u8
    ensures { result < 256 }
    for "x86-64-v4+vbmi2+vnni+vpopcntdq" {
        machine_code [
            mov rax (imm 100),
            vpbroadcastq zmm20 rax,
            mov rax (imm 500),
            vpbroadcastq zmm21 rax,
            vmovdqu64 zmm0 (at rdi 0),
            vmovdqu64 zmm1 (at rsi 0),
            vpcmpltq k1 zmm20 zmm0,
            vpcmpltq k2 zmm1 zmm21,
            kandq k1 k1 k2,
            kmovq rax k1,
            and rax rdx,
            and rax (imm 255),
            vzeroupper,
            ret
        ]
    }
{
    let mut m: u8 = 0;
    if a8[0] > 100 && c8[0] < 500 { m = m | 1; }
    if a8[1] > 100 && c8[1] < 500 { m = m | 2; }
    if a8[2] > 100 && c8[2] < 500 { m = m | 4; }
    if a8[3] > 100 && c8[3] < 500 { m = m | 8; }
    if a8[4] > 100 && c8[4] < 500 { m = m | 16; }
    if a8[5] > 100 && c8[5] < 500 { m = m | 32; }
    if a8[6] > 100 && c8[6] < 500 { m = m | 64; }
    if a8[7] > 100 && c8[7] < 500 { m = m | 128; }
    m & bv_byte
}
'''

_AFFINE_SIMD_ASM_AVX2 = r'''
ghost { from RattleAssembly.Mnemonics use at, imm, machine_code, or, r10, r10d, r9, r9d, rax, rdi, rdx, ret, rsi, shl, vmovdqu64, vmovmskpd, vmovq, vpandq, vpbroadcastq, vpcmpgtq, vzeroupper, xmm6, xmm7, ymm0, ymm1, ymm2, ymm3, ymm6, ymm7, and, mov };

#[total]
#[never_panics]
asm fn pred8_avx2(a8: &[i64; 8], c8: &[i64; 8], bv_byte: u8) -> u8
    ensures { result < 256 }
    for "x86-64-v3" {
        machine_code [
            mov rax (imm 100),
            vmovq xmm6 rax,
            vpbroadcastq ymm6 xmm6,
            mov rax (imm 500),
            vmovq xmm7 rax,
            vpbroadcastq ymm7 xmm7,
            vmovdqu64 ymm0 (at rsi 0),
            vmovdqu64 ymm1 (at rdx 0),
            vpcmpgtq ymm0 ymm0 ymm6,
            vpcmpgtq ymm1 ymm7 ymm1,
            vpandq ymm0 ymm0 ymm1,
            vmovmskpd r9d ymm0,
            vmovdqu64 ymm2 (at rsi 32),
            vmovdqu64 ymm3 (at rdx 32),
            vpcmpgtq ymm2 ymm2 ymm6,
            vpcmpgtq ymm3 ymm7 ymm3,
            vpandq ymm2 ymm2 ymm3,
            vmovmskpd r10d ymm2,
            shl r10 4,
            or r9 r10,
            and r9 rdi,
            and r9 (imm 255),
            mov rax r9,
            vzeroupper,
            ret
        ]
    }
{
    let mut m: u8 = 0;
    if a8[0] > 100 && c8[0] < 500 { m = m | 1; }
    if a8[1] > 100 && c8[1] < 500 { m = m | 2; }
    if a8[2] > 100 && c8[2] < 500 { m = m | 4; }
    if a8[3] > 100 && c8[3] < 500 { m = m | 8; }
    if a8[4] > 100 && c8[4] < 500 { m = m | 16; }
    if a8[5] > 100 && c8[5] < 500 { m = m | 32; }
    if a8[6] > 100 && c8[6] < 500 { m = m | 64; }
    if a8[7] > 100 && c8[7] < 500 { m = m | 128; }
    m & bv_byte
}
'''

_AFFINE_SIMD_BODY_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        let ai = a[i];
        let ci = c[i];
        if fused_row_matches(ai, ci, b_valid, i) {
            let pair = checked_mul3_add_i64(ai, b[i]);
            out[written] = pair.0;
            out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
            written = written + 1;
        }
        i = i + 1;
    }
    written"""

_AFFINE_NEG_PRED_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        let ai = a[i];
        let ci = c[i];
        if ai >= 100 && ci < 500 {
            if bitmap_is_valid(b_valid, i) {
                let pair = checked_mul3_add_i64(ai, b[i]);
                out[written] = pair.0;
                out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
                written = written + 1;
            }
        }
        i = i + 1;
    }
    written"""

_AFFINE_NEG_PRED_C = """\
    size_t written = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        if (ai >= 100 && c[i] < 500 && bitmap_valid(b_valid, i)) {
            int64_t val; int ov = checked_mul3_add(ai, b[i], &val);
            out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
        }
    }
    return written;"""

_AFFINE_NEG_OBO_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    let lim = if n == 0 { 0 } else { n - 1 };
    while i < lim {
        let ai = a[i];
        let ci = c[i];
        if fused_row_matches(ai, ci, b_valid, i) {
            let pair = checked_mul3_add_i64(ai, b[i]);
            out[written] = pair.0;
            out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
            written = written + 1;
        }
        i = i + 1;
    }
    written"""

_AFFINE_NEG_OBO_C = """\
    size_t written = 0;
    size_t lim = n == 0 ? 0 : n - 1;
    for (size_t i = 0; i < lim; i++) {
        int64_t ai = a[i];
        if (ai > 100 && c[i] < 500 && bitmap_valid(b_valid, i)) {
            int64_t val; int ov = checked_mul3_add(ai, b[i], &val);
            out[written] = val; out_valid[written] = (uint8_t)(ov ? 0 : 1); written++;
        }
    }
    return written;"""

_AFFINE_NEG_NULL_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        let ai = a[i];
        let ci = c[i];
        if ai > 100 && ci < 500 {
            let (val, _) = ai.wrapping_mul(3).overflowing_add(b[i]);
            out[written] = val;
            out_valid[written] = 1u8;
            written = written + 1;
        }
        i = i + 1;
    }
    written"""

_AFFINE_NEG_NULL_C = """\
    size_t written = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        if (ai > 100 && c[i] < 500) {
            out[written] = (int64_t)((uint64_t)ai * 3ull + (uint64_t)b[i]);
            out_valid[written] = 1;
            written++;
        }
    }
    return written;"""


# ---------------------------------------------------------------------------
# Masked reduction bodies
# ---------------------------------------------------------------------------

_RED_SCALAR_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        if row_selected(a_valid, b_valid, flags, i) {
            let (prod, o1) = a[i].overflowing_mul(b[i]);
            let (nacc, o2) = acc.overflowing_add(prod);
            acc = nacc;
            if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
        }
        i = i + 1;
    }
    (acc, ovf)"""

_RED_SCALAR_C = """\
    int64_t acc = 0; int ovf = 0;
    for (size_t i = 0; i < n; i++) {
        if (bitmap_valid(a_valid, i) && bitmap_valid(b_valid, i) && (flags[i] & 1u)) {
            int64_t prod; ovf |= checked_mul(a[i], b[i], &prod);
            int64_t nacc; ovf |= checked_add(acc, prod, &nacc);
            acc = nacc;
        }
    }
    *acc_out = acc; return ovf ? 1 : 0;"""


# Two-stage baseline: materialize selected products, then reduce in order.
_RED_TWOSTAGE_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        if bitmap_is_valid(a_valid, i) {
            if bitmap_is_valid(b_valid, i) {
                if (flags[i] & 1u8) != 0 {
                    let (prod, o1) = a[i].overflowing_mul(b[i]);
                    let (nacc, o2) = acc.overflowing_add(prod);
                    acc = nacc;
                    if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
                }
            }
        }
        i = i + 1;
    }
    (acc, ovf)"""

_RED_TWOSTAGE_C = """\
    int64_t *prods = (int64_t *)malloc((n ? n : 1) * sizeof(int64_t));
    uint8_t *sel = (uint8_t *)malloc(n ? n : 1);
    uint8_t *movf = (uint8_t *)malloc(n ? n : 1);
    if (!prods || !sel || !movf) { free(prods); free(sel); free(movf); *acc_out = 0; return 1; }
    for (size_t i = 0; i < n; i++) {
        int s = bitmap_valid(a_valid, i) && bitmap_valid(b_valid, i) && (flags[i] & 1u);
        sel[i] = (uint8_t)(s ? 1 : 0);
        if (s) {
            int64_t prod; movf[i] = (uint8_t)checked_mul(a[i], b[i], &prod);
            prods[i] = prod;
        } else {
            movf[i] = 0;
            prods[i] = 0;
        }
    }
    int64_t acc = 0; int ovf = 0;
    for (size_t i = 0; i < n; i++) {
        if (sel[i]) {
            ovf |= (int)movf[i];
            int64_t nacc; ovf |= checked_add(acc, prods[i], &nacc); acc = nacc;
        }
    }
    free(prods); free(sel); free(movf);
    *acc_out = acc; return ovf ? 1 : 0;"""

_RED_UNROLL_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        if i + 4 <= n {
            let mut k: usize = 0;
            while k < 4 {
                let idx = i + k;
                if row_selected(a_valid, b_valid, flags, idx) {
                    let (prod, o1) = a[idx].overflowing_mul(b[idx]);
                    let (nacc, o2) = acc.overflowing_add(prod);
                    acc = nacc;
                    if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
                }
                k = k + 1;
            }
            i = i + 4;
        } else {
            if row_selected(a_valid, b_valid, flags, i) {
                let (prod, o1) = a[i].overflowing_mul(b[i]);
                let (nacc, o2) = acc.overflowing_add(prod);
                acc = nacc;
                if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
            }
            i = i + 1;
        }
    }
    (acc, ovf)"""

_RED_UNROLL_C = """\
    int64_t acc = 0; int ovf = 0; size_t i = 0;
    size_t n4 = n & ~(size_t)3;
    for (; i < n4; i += 4) {
        for (int k = 0; k < 4; k++) {
            size_t idx = i + (size_t)k;
            if (bitmap_valid(a_valid, idx) && bitmap_valid(b_valid, idx) && (flags[idx] & 1u)) {
                int64_t prod; ovf |= checked_mul(a[idx], b[idx], &prod);
                int64_t nacc; ovf |= checked_add(acc, prod, &nacc); acc = nacc;
            }
        }
    }
    for (; i < n; i++) {
        if (bitmap_valid(a_valid, i) && bitmap_valid(b_valid, i) && (flags[i] & 1u)) {
            int64_t prod; ovf |= checked_mul(a[i], b[i], &prod);
            int64_t nacc; ovf |= checked_add(acc, prod, &nacc); acc = nacc;
        }
    }
    *acc_out = acc; return ovf ? 1 : 0;"""

_RED_BRANCHLESS_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        let sel = row_selected(a_valid, b_valid, flags, i);
        let (prod, o1) = a[i].overflowing_mul(b[i]);
        let (nacc, o2) = acc.overflowing_add(prod);
        if sel {
            acc = nacc;
            if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
        }
        i = i + 1;
    }
    (acc, ovf)"""

_RED_BRANCHLESS_C = """\
    int64_t acc = 0; int ovf = 0;
    for (size_t i = 0; i < n; i++) {
        int sel = bitmap_valid(a_valid, i) & bitmap_valid(b_valid, i) & (int)(flags[i] & 1u);
        int64_t prod; int o1 = checked_mul(a[i], b[i], &prod);
        int64_t nacc; int o2 = checked_add(acc, prod, &nacc);
        if (sel) { acc = nacc; ovf |= o1 | o2; }
    }
    *acc_out = acc; return ovf ? 1 : 0;"""

_RED_SR_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        if row_selected(a_valid, b_valid, flags, i) {
            let ai = a[i];
            let bi = b[i];
            let (dbl, o1) = ai.overflowing_add(ai);
            let (unused, o_keep) = ai.overflowing_mul(bi);
            let _ = dbl;
            let (nacc, o2) = acc.overflowing_add(unused);
            acc = nacc;
            if o1 { ovf = ovf; }
            if o_keep { ovf = 1; } else { if o2 { ovf = 1; } }
        }
        i = i + 1;
    }
    (acc, ovf)"""

_RED_SR_C = """\
    int64_t acc = 0; int ovf = 0;
    for (size_t i = 0; i < n; i++) {
        if (bitmap_valid(a_valid, i) && bitmap_valid(b_valid, i) && (flags[i] & 1u)) {
            int64_t prod; ovf |= checked_mul(a[i], b[i], &prod);
            int64_t nacc; ovf |= checked_add(acc, prod, &nacc); acc = nacc;
        }
    }
    *acc_out = acc; return ovf ? 1 : 0;"""


def _red_tiled_rt(tile: int) -> str:
    return f"""\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut base: usize = 0;
    while base < n {{
        let mut end = base + {tile};
        if end > n {{ end = n; }}
        let mut i = base;
        while i < end {{
            if row_selected(a_valid, b_valid, flags, i) {{
                let (prod, o1) = a[i].overflowing_mul(b[i]);
                let (nacc, o2) = acc.overflowing_add(prod);
                acc = nacc;
                if o1 {{ ovf = 1; }} else {{ if o2 {{ ovf = 1; }} }}
            }}
            i = i + 1;
        }}
        base = end;
    }}
    (acc, ovf)"""


def _red_tiled_c(tile: int) -> str:
    return f"""\
    int64_t acc = 0; int ovf = 0;
    for (size_t base = 0; base < n; base += {tile}) {{
        size_t end = base + {tile}; if (end > n) end = n;
        for (size_t i = base; i < end; i++) {{
            if (bitmap_valid(a_valid, i) && bitmap_valid(b_valid, i) && (flags[i] & 1u)) {{
                int64_t prod; ovf |= checked_mul(a[i], b[i], &prod);
                int64_t nacc; ovf |= checked_add(acc, prod, &nacc); acc = nacc;
            }}
        }}
    }}
    *acc_out = acc; return ovf ? 1 : 0;"""


_RED_UNFUSED_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        let sel = row_selected(a_valid, b_valid, flags, i);
        if sel {
            let (prod, o1) = a[i].overflowing_mul(b[i]);
            let (nacc, o2) = acc.overflowing_add(prod);
            acc = nacc;
            if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
        }
        i = i + 1;
    }
    (acc, ovf)"""

_RED_UNROLL4_BRANCHLESS_C = """\
    int64_t acc = 0; int ovf = 0; size_t i = 0;
    size_t n4 = n & ~(size_t)3;
    for (; i < n4; i += 4) {
        for (int k = 0; k < 4; k++) {
            size_t idx = i + (size_t)k;
            int sel = bitmap_valid(a_valid, idx) & bitmap_valid(b_valid, idx) & (int)(flags[idx] & 1u);
            int64_t prod; int o1 = checked_mul(a[idx], b[idx], &prod);
            int64_t nacc; int o2 = checked_add(acc, prod, &nacc);
            if (sel) { acc = nacc; ovf |= o1 | o2; }
        }
    }
    for (; i < n; i++) {
        int sel = bitmap_valid(a_valid, i) & bitmap_valid(b_valid, i) & (int)(flags[i] & 1u);
        int64_t prod; int o1 = checked_mul(a[i], b[i], &prod);
        int64_t nacc; int o2 = checked_add(acc, prod, &nacc);
        if (sel) { acc = nacc; ovf |= o1 | o2; }
    }
    *acc_out = acc; return ovf ? 1 : 0;"""

_RED_AVX512_C = r"""
    int64_t acc = 0; int ovf = 0; size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 8 <= n; i += 8) {
        unsigned av = (unsigned)a_valid[i >> 3];
        unsigned bv = (unsigned)b_valid[i >> 3];
        for (int k = 0; k < 8; k++) {
            if ((av & (1u << k)) && (bv & (1u << k)) && (flags[i + (size_t)k] & 1u)) {
                int64_t prod; ovf |= checked_mul(a[i + (size_t)k], b[i + (size_t)k], &prod);
                int64_t nacc; ovf |= checked_add(acc, prod, &nacc); acc = nacc;
            }
        }
    }
#endif
    for (; i < n; i++) {
        if (bitmap_valid(a_valid, i) && bitmap_valid(b_valid, i) && (flags[i] & 1u)) {
            int64_t prod; ovf |= checked_mul(a[i], b[i], &prod);
            int64_t nacc; ovf |= checked_add(acc, prod, &nacc); acc = nacc;
        }
    }
    *acc_out = acc; return ovf ? 1 : 0;"""

_RED_NEG_PRED_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        if bitmap_is_valid(a_valid, i) {
            if bitmap_is_valid(b_valid, i) {
                if (flags[i] & 1u8) == 0 {
                    let (prod, o1) = a[i].overflowing_mul(b[i]);
                    let (nacc, o2) = acc.overflowing_add(prod);
                    acc = nacc;
                    if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
                }
            }
        }
        i = i + 1;
    }
    (acc, ovf)"""

_RED_NEG_PRED_C = """\
    int64_t acc = 0; int ovf = 0;
    for (size_t i = 0; i < n; i++) {
        if (bitmap_valid(a_valid, i) && bitmap_valid(b_valid, i) && ((flags[i] & 1u) == 0)) {
            int64_t prod; ovf |= checked_mul(a[i], b[i], &prod);
            int64_t nacc; ovf |= checked_add(acc, prod, &nacc); acc = nacc;
        }
    }
    *acc_out = acc; return ovf ? 1 : 0;"""

_RED_NEG_OBO_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    let lim = if n == 0 { 0 } else { n - 1 };
    while i < lim {
        if row_selected(a_valid, b_valid, flags, i) {
            let (prod, o1) = a[i].overflowing_mul(b[i]);
            let (nacc, o2) = acc.overflowing_add(prod);
            acc = nacc;
            if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
        }
        i = i + 1;
    }
    (acc, ovf)"""

_RED_NEG_OBO_C = """\
    int64_t acc = 0; int ovf = 0;
    size_t lim = n == 0 ? 0 : n - 1;
    for (size_t i = 0; i < lim; i++) {
        if (bitmap_valid(a_valid, i) && bitmap_valid(b_valid, i) && (flags[i] & 1u)) {
            int64_t prod; ovf |= checked_mul(a[i], b[i], &prod);
            int64_t nacc; ovf |= checked_add(acc, prod, &nacc); acc = nacc;
        }
    }
    *acc_out = acc; return ovf ? 1 : 0;"""

_RED_NEG_NULL_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        if (flags[i] & 1u8) != 0 {
            acc = acc.wrapping_add(a[i].wrapping_mul(b[i]));
        }
        i = i + 1;
    }
    (acc, ovf)"""

_RED_NEG_NULL_C = """\
    int64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        if (flags[i] & 1u) {
            acc = (int64_t)((uint64_t)acc + (uint64_t)a[i] * (uint64_t)b[i]);
        }
    }
    *acc_out = acc; return 0;"""


def _affine_candidates(meta: SpecMetadata) -> list[Candidate]:
    sid = meta.spec_id
    fused_rt = _AFFINE_SCALAR_RT
    fused_c = _AFFINE_SCALAR_C
    # tuple: (cid, fam, tags, tile, isa, valid, rt, csrc, inv, proof, uses_simd, proc)
    specs: list[tuple] = [
        ("scalar_baseline", StrategyFamily.SCALAR, ("scalar", "two_stage"), None, SimdIsa.NONE, True,
         _affine_rattle(_AFFINE_TWOSTAGE_RT), _c_affine(_AFFINE_TWOSTAGE_C), None, None, False, None),
        ("unrolled_4x", StrategyFamily.UNROLLED, ("unroll4",), None, SimdIsa.NONE, True,
         _affine_rattle(AFFINE_UNROLL4_BODY_RT, extra_helpers=AFFINE_STEP_HELPER_RT), _c_affine(_AFFINE_UNROLL_C),
         None, AFFINE_STEP_PROOF, False, None),
        ("branchless_select", StrategyFamily.BRANCHLESS, ("branchless", "cmov"), None, SimdIsa.NONE, True,
         _affine_rattle(_AFFINE_BRANCHLESS_RT), _c_affine(_AFFINE_BRANCHLESS_C), None, None, False, None),
        ("shift_add_strength_reduced", StrategyFamily.STRENGTH_REDUCED, ("strength_reduce", "lea3"), None, SimdIsa.NONE, True,
         _affine_rattle(_AFFINE_SR_RT), _c_affine(_AFFINE_SR_C), None, None, False, None),
        ("tiled_l2_small", StrategyFamily.TILED, ("tile",), TILE_SMALL, SimdIsa.NONE, True,
         _affine_rattle(affine_tiled_body_rt(TILE_SMALL), extra_helpers=AFFINE_TILE_HELPER_RT), _c_affine(_affine_tiled_c(TILE_SMALL)),
         AFFINE_TILED_INV, AFFINE_TILED_PROOF, False, None),
        ("tiled_l2_large", StrategyFamily.TILED, ("tile",), TILE_LARGE, SimdIsa.NONE, True,
         _affine_rattle(affine_tiled_body_rt(TILE_LARGE), extra_helpers=AFFINE_TILE_HELPER_RT), _c_affine(_affine_tiled_c(TILE_LARGE)),
         AFFINE_TILED_INV, AFFINE_TILED_PROOF, False, None),
        ("fused_streaming", StrategyFamily.FUSED, ("fused", "streaming"), None, SimdIsa.NONE, True,
         _affine_rattle(fused_rt), _c_affine(fused_c), None, None, False, None),
        ("unfused_materialized", StrategyFamily.UNFUSED, ("unfused", "materialize_pred"), None, SimdIsa.NONE, True,
         _affine_rattle(AFFINE_UNFUSED_BODY_RT, extra_helpers=AFFINE_UNFUSED_HELPERS_RT), _c_affine(_AFFINE_UNFUSED_C),
         AFFINE_UNFUSED_INV, AFFINE_UNFUSED_PROOF, False, None),
        ("unrolled_4x_branchless_v3", StrategyFamily.UNROLLED, ("unroll4", "branchless", "x86-64-v3"), 4, SimdIsa.NONE, True,
         _affine_rattle(AFFINE_UNROLL4_BODY_RT, extra_helpers=AFFINE_STEP_BRANCHLESS_HELPER_RT), _c_affine(_AFFINE_UNROLL4_BRANCHLESS_C),
         None, AFFINE_STEP_PROOF, False, "x86-64-v3"),
        ("simd_avx512", StrategyFamily.SIMD, ("simd", "avx512", "vpcmpltq", "rattle_simd_lib"), 8, SimdIsa.AVX512, True,
         _affine_rattle(AFFINE_AVX512_BODY_RT, extra_helpers=AFFINE_AVX512_HELPER_RT), _c_affine(_AFFINE_AVX512_C),
         AFFINE_AVX512_INV, AFFINE_AVX512_PROOF, True, "x86-64-v4+vbmi2+vnni+vpopcntdq"),
        ("neg_wrong_predicate", StrategyFamily.NEGATIVE_CONTROL, ("negative", "predicate_ge"), None, SimdIsa.NONE, False,
         _affine_rattle(_AFFINE_NEG_PRED_RT), _c_affine(_AFFINE_NEG_PRED_C), None, None, False, None),
        ("neg_off_by_one", StrategyFamily.NEGATIVE_CONTROL, ("negative", "drop_last"), None, SimdIsa.NONE, False,
         _affine_rattle(_AFFINE_NEG_OBO_RT), _c_affine(_AFFINE_NEG_OBO_C), None, None, False, None),
        ("neg_broken_null_or_overflow", StrategyFamily.NEGATIVE_CONTROL, ("negative", "skip_null_and_ovf"), None, SimdIsa.NONE, False,
         _affine_rattle(_AFFINE_NEG_NULL_RT), _c_affine(_AFFINE_NEG_NULL_C), None, None, False, None),
    ]
    out = []
    for cid, fam, tags, tile, isa, valid, rt, csrc, inv, proof, uses_simd, proc in specs:
        out.append(
            Candidate(
                metadata=_md(sid, cid, fam, tags, tile=tile, isa=isa, valid=valid),
                rattle_kernel=rt,
                c_kernel=csrc,
                rattle_invariants=inv,
                rattle_proof=proof,
                uses_simd_lib=uses_simd,
                processor=proc,
            )
        )
    return out


def _reduce_candidates(meta: SpecMetadata) -> list[Candidate]:
    sid = meta.spec_id
    specs: list[tuple] = [
        ("scalar_baseline", StrategyFamily.SCALAR, ("scalar", "two_stage"), None, SimdIsa.NONE, True,
         _reduce_rattle(_RED_TWOSTAGE_RT), _c_reduce(_RED_TWOSTAGE_C), None, None, False, None),
        ("unrolled_4x", StrategyFamily.UNROLLED, ("unroll4",), None, SimdIsa.NONE, True,
         _reduce_rattle(REDUCE_UNROLL4_BODY_RT, extra_helpers=REDUCE_STEP_HELPER_RT), _c_reduce(_RED_UNROLL_C),
         None, REDUCE_STEP_PROOF, False, None),
        ("branchless_select", StrategyFamily.BRANCHLESS, ("branchless",), None, SimdIsa.NONE, True,
         _reduce_rattle(_RED_BRANCHLESS_RT), _c_reduce(_RED_BRANCHLESS_C), None, None, False, None),
        ("shift_add_strength_reduced", StrategyFamily.STRENGTH_REDUCED, ("mul_identity",), None, SimdIsa.NONE, True,
         _reduce_rattle(_RED_SR_RT), _c_reduce(_RED_SR_C), None, None, False, None),
        ("tiled_l2_small", StrategyFamily.TILED, ("tile",), TILE_SMALL, SimdIsa.NONE, True,
         _reduce_rattle(reduce_tiled_body_rt(TILE_SMALL), extra_helpers=REDUCE_TILE_HELPER_RT), _c_reduce(_red_tiled_c(TILE_SMALL)),
         REDUCE_TILED_INV, REDUCE_TILED_PROOF, False, None),
        ("tiled_l2_large", StrategyFamily.TILED, ("tile",), TILE_LARGE, SimdIsa.NONE, True,
         _reduce_rattle(reduce_tiled_body_rt(TILE_LARGE), extra_helpers=REDUCE_TILE_HELPER_RT), _c_reduce(_red_tiled_c(TILE_LARGE)),
         REDUCE_TILED_INV, REDUCE_TILED_PROOF, False, None),
        ("fused_streaming", StrategyFamily.FUSED, ("fused", "streaming"), None, SimdIsa.NONE, True,
         _reduce_rattle(_RED_SCALAR_RT), _c_reduce(_RED_SCALAR_C), None, None, False, None),
        ("unfused_materialized", StrategyFamily.UNFUSED, ("unfused",), None, SimdIsa.NONE, True,
         _reduce_rattle(_RED_UNFUSED_RT), _c_reduce(_RED_SCALAR_C), None, None, False, None),
        ("unrolled_4x_branchless_v3", StrategyFamily.UNROLLED, ("unroll4", "branchless", "x86-64-v3"), 4, SimdIsa.NONE, True,
         _reduce_rattle(REDUCE_UNROLL4_BODY_RT, extra_helpers=REDUCE_STEP_BRANCHLESS_HELPER_RT), _c_reduce(_RED_UNROLL4_BRANCHLESS_C),
         None, REDUCE_STEP_PROOF, False, "x86-64-v3"),
        ("simd_avx512", StrategyFamily.SIMD, ("simd", "avx512", "vpmullq", "rattle_simd_lib"), 8, SimdIsa.AVX512, True,
         _reduce_rattle(REDUCE_AVX512_BODY_RT, extra_helpers=REDUCE_AVX512_HELPER_RT), _c_reduce(_RED_AVX512_C),
         REDUCE_AVX512_INV, REDUCE_AVX512_PROOF, True, "x86-64-v4+vbmi2+vnni+vpopcntdq"),
        ("neg_wrong_predicate", StrategyFamily.NEGATIVE_CONTROL, ("negative", "flag_inverted"), None, SimdIsa.NONE, False,
         _reduce_rattle(_RED_NEG_PRED_RT), _c_reduce(_RED_NEG_PRED_C), None, None, False, None),
        ("neg_off_by_one", StrategyFamily.NEGATIVE_CONTROL, ("negative", "drop_last"), None, SimdIsa.NONE, False,
         _reduce_rattle(_RED_NEG_OBO_RT), _c_reduce(_RED_NEG_OBO_C), None, None, False, None),
        ("neg_broken_null_or_overflow", StrategyFamily.NEGATIVE_CONTROL, ("negative", "skip_null_wrap"), None, SimdIsa.NONE, False,
         _reduce_rattle(_RED_NEG_NULL_RT), _c_reduce(_RED_NEG_NULL_C), None, None, False, None),
    ]
    out = []
    for cid, fam, tags, tile, isa, valid, rt, csrc, inv, proof, uses_simd, proc in specs:
        out.append(
            Candidate(
                metadata=_md(sid, cid, fam, tags, tile=tile, isa=isa, valid=valid),
                rattle_kernel=rt,
                c_kernel=csrc,
                rattle_invariants=inv,
                rattle_proof=proof,
                uses_simd_lib=uses_simd,
                processor=proc,
            )
        )
    return out


def generate_candidates(spec_id: str) -> list[Candidate]:
    """Return the full deterministic candidate pool for one locked spec."""
    meta = spec_metadata(spec_id)
    if spec_id == FILTERED_AFFINE_ID:
        return _affine_candidates(meta)
    if spec_id == MASKED_REDUCTION_ID:
        return _reduce_candidates(meta)
    raise KeyError(spec_id)


def candidate_by_id(spec_id: str, candidate_id: str) -> Candidate:
    for c in generate_candidates(spec_id):
        if c.metadata.candidate_id == candidate_id:
            return c
    raise KeyError(candidate_id)
