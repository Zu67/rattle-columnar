/* Scalar / branchless / unroll / tiled kernels.
 * Compile: -O3 -fPIC -fno-lto   (NO -mavx*)
 */
#include "kernels_common.h"

KernelResult hw_scalar_ref(const int64_t *a, const int64_t *b, const int64_t *c,
                           const uint8_t *bv, int64_t *out, size_t n) {
    return scalar_tail(a, b, c, bv, out, n, 0, 0, 0);
}

KernelResult hw_scalar_bounds_checked(const int64_t *a, const int64_t *b, const int64_t *c,
                                      const uint8_t *bv, int64_t *out, size_t n,
                                      size_t a_len, size_t b_len, size_t c_len,
                                      size_t bv_len, size_t out_len) {
    KernelResult z = {0, 0};
    if (a == NULL || b == NULL || c == NULL || bv == NULL || out == NULL) {
        return z;
    }
    if (n > a_len || n > b_len || n > c_len || n > out_len) {
        return z;
    }
    size_t need_bv = (n + 7u) / 8u;
    if (need_bv > bv_len) {
        return z;
    }
    size_t w = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        if (i >= a_len || i >= b_len || i >= c_len || i >= out_len) {
            break;
        }
        size_t bidx = i >> 3;
        if (bidx >= bv_len) {
            break;
        }
        int64_t ai = a[i];
        int64_t ci = c[i];
        uint8_t byte = bv[bidx];
        int valid = (int)((byte >> (i & 7u)) & 1u);
        if (ai > HW_PRED_A_GT && ci < HW_PRED_C_LT && valid) {
            if (w >= out_len) {
                break;
            }
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    return kernel_result(w, acc);
}

KernelResult hw_scalar_bounds_elim(const int64_t *restrict a, const int64_t *restrict b,
                                   const int64_t *restrict c, const uint8_t *restrict bv,
                                   int64_t *restrict out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int64_t ci = c[i];
        if (ai > HW_PRED_A_GT && ci < HW_PRED_C_LT && ((bv[i >> 3] >> (i & 7u)) & 1u)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    return kernel_result(w, acc);
}

KernelResult hw_branchless(const int64_t *restrict a, const int64_t *restrict b,
                           const int64_t *restrict c, const uint8_t *restrict bv,
                           int64_t *restrict out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int64_t ci = c[i];
        int64_t bi = b[i];
        uint64_t pred = (uint64_t)(ai > HW_PRED_A_GT)
                      & (uint64_t)(ci < HW_PRED_C_LT)
                      & bit_valid(bv, i);
        int64_t proj = wrap_proj(ai, bi);
        out[w] = proj;
        w += (size_t)pred;
        acc += (uint64_t)proj & (uint64_t)(-(int64_t)pred);
    }
    return kernel_result(w, acc);
}

KernelResult hw_fused_unroll2(const int64_t *restrict a, const int64_t *restrict b,
                              const int64_t *restrict c, const uint8_t *restrict bv,
                              int64_t *restrict out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        int64_t ai0 = a[i], ai1 = a[i + 1];
        int64_t ci0 = c[i], ci1 = c[i + 1];
        int64_t bi0 = b[i], bi1 = b[i + 1];
        uint64_t p0 = (uint64_t)(ai0 > HW_PRED_A_GT) & (uint64_t)(ci0 < HW_PRED_C_LT) & bit_valid(bv, i);
        uint64_t p1 = (uint64_t)(ai1 > HW_PRED_A_GT) & (uint64_t)(ci1 < HW_PRED_C_LT) & bit_valid(bv, i + 1);
        int64_t pr0 = wrap_proj(ai0, bi0);
        int64_t pr1 = wrap_proj(ai1, bi1);
        out[w] = pr0;
        w += (size_t)p0;
        acc += (uint64_t)pr0 & (uint64_t)(-(int64_t)p0);
        out[w] = pr1;
        w += (size_t)p1;
        acc += (uint64_t)pr1 & (uint64_t)(-(int64_t)p1);
    }
    return scalar_tail(a, b, c, bv, out, n, i, w, acc);
}

KernelResult hw_fused_unroll4(const int64_t *restrict a, const int64_t *restrict b,
                              const int64_t *restrict c, const uint8_t *restrict bv,
                              int64_t *restrict out, size_t n) {
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        for (int k = 0; k < 4; k++) {
            int64_t ai = a[i + (size_t)k];
            int64_t ci = c[i + (size_t)k];
            int64_t bi = b[i + (size_t)k];
            uint64_t pred = (uint64_t)(ai > HW_PRED_A_GT)
                          & (uint64_t)(ci < HW_PRED_C_LT)
                          & bit_valid(bv, i + (size_t)k);
            int64_t proj = wrap_proj(ai, bi);
            out[w] = proj;
            w += (size_t)pred;
            acc += (uint64_t)proj & (uint64_t)(-(int64_t)pred);
        }
    }
    return scalar_tail(a, b, c, bv, out, n, i, w, acc);
}

static KernelResult run_tiled(const int64_t *a, const int64_t *b, const int64_t *c,
                              const uint8_t *bv, int64_t *out, size_t n, int aligned) {
    size_t w = 0;
    uint64_t acc = 0;
    size_t i = 0;
    const size_t tile = HW_L1_TILE_ROWS;
    for (; i + tile <= n; i += tile) {
        const int64_t *ta = a + i;
        const int64_t *tb = b + i;
        const int64_t *tc = c + i;
        if (aligned) {
#if defined(__GNUC__)
            __builtin_prefetch(ta + tile, 0, 3);
            __builtin_prefetch(tb + tile, 0, 3);
            __builtin_prefetch(tc + tile, 0, 3);
#endif
        }
        for (size_t k = 0; k < tile; k++) {
            int64_t ai = ta[k];
            if (row_matches(ai, tc[k], bv, i + k)) {
                int64_t proj = wrap_proj(ai, tb[k]);
                out[w++] = proj;
                acc += (uint64_t)proj;
            }
        }
    }
    return scalar_tail(a, b, c, bv, out, n, i, w, acc);
}

KernelResult hw_aligned_tiled(const int64_t *a, const int64_t *b, const int64_t *c,
                              const uint8_t *bv, int64_t *out, size_t n) {
    return run_tiled(a, b, c, bv, out, n, 1);
}

KernelResult hw_unaligned_untiled(const int64_t *a, const int64_t *b, const int64_t *c,
                                  const uint8_t *bv, int64_t *out, size_t n) {
    return hw_scalar_bounds_elim(a, b, c, bv, out, n);
}

KernelResult hw_scalar_bounds_checked_n(const int64_t *a, const int64_t *b,
                                        const int64_t *c, const uint8_t *bv,
                                        int64_t *out, size_t n) {
    size_t bv_len = (n + 7u) / 8u;
    return hw_scalar_bounds_checked(a, b, c, bv, out, n, n, n, n, bv_len, n);
}
