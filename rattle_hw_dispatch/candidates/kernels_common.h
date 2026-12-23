/* Shared scalar helpers. Included by every kernel TU. No SIMD. */
#ifndef RATTLE_HW_DISPATCH_KERNELS_COMMON_H
#define RATTLE_HW_DISPATCH_KERNELS_COMMON_H

#include "kernels.h"

static inline int64_t wrap_proj(int64_t ai, int64_t bi) {
    return (int64_t)((uint64_t)ai * 3ull + (uint64_t)bi);
}

static inline uint64_t bit_valid(const uint8_t *bv, size_t i) {
    return (uint64_t)((bv[i >> 3] >> (i & 7u)) & 1u);
}

static inline int row_matches(int64_t ai, int64_t ci, const uint8_t *bv, size_t i) {
    return (ai > HW_PRED_A_GT) && (ci < HW_PRED_C_LT) && (int)bit_valid(bv, i);
}

static inline KernelResult kernel_result(size_t w, uint64_t acc) {
    KernelResult r;
    r.written = (uint64_t)w;
    r.reduce_sum = (int64_t)acc;
    return r;
}

static inline KernelResult scalar_tail(
    const int64_t *a, const int64_t *b, const int64_t *c, const uint8_t *bv,
    int64_t *out, size_t n, size_t i, size_t w, uint64_t acc
) {
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (row_matches(ai, c[i], bv, i)) {
            int64_t proj = wrap_proj(ai, b[i]);
            out[w++] = proj;
            acc += (uint64_t)proj;
        }
    }
    return kernel_result(w, acc);
}

#endif /* RATTLE_HW_DISPATCH_KERNELS_COMMON_H */
