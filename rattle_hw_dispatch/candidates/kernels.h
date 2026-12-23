/* Track 3 C ABI for columnar i64 filter + masked projection + wrapping reduction.
 *
 * Query (Arrow LSB-first validity bitmap on column b):
 *   SELECT compact(a*3 + b), SUM(a*3 + b)
 *   WHERE a > 100 AND c < 500 AND b IS NOT NULL
 *
 * Arithmetic is wrapping i64 (uint64 two's-complement), matching the Rattle
 * `wrapping_mul` / `wrapping_add` semantics used by phase2/phase3.
 *
 * Every kernel returns the same KernelResult and writes the same compact
 * prefix of `out[0 .. written)`. Callers must provide `out` with at least
 * `n` i64 slots.
 */
#ifndef RATTLE_HW_DISPATCH_KERNELS_H
#define RATTLE_HW_DISPATCH_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KernelResult {
    uint64_t written;
    int64_t reduce_sum;
} KernelResult;

typedef KernelResult (*kernel_fn)(
    const int64_t *a,
    const int64_t *b,
    const int64_t *c,
    const uint8_t *bv,
    int64_t *out,
    size_t n
);

#define HW_PRED_A_GT  100
#define HW_PRED_C_LT  500
#define HW_L1_TILE_ROWS 512

/* Scalar / branchless / unroll / alignment / bounds-check variants. */
KernelResult hw_scalar_ref(const int64_t *a, const int64_t *b, const int64_t *c,
                           const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_scalar_bounds_checked(const int64_t *a, const int64_t *b, const int64_t *c,
                                      const uint8_t *bv, int64_t *out, size_t n,
                                      size_t a_len, size_t b_len, size_t c_len,
                                      size_t bv_len, size_t out_len);
KernelResult hw_scalar_bounds_checked_n(const int64_t *a, const int64_t *b, const int64_t *c,
                                        const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_scalar_bounds_elim(const int64_t *a, const int64_t *b, const int64_t *c,
                                   const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_branchless(const int64_t *a, const int64_t *b, const int64_t *c,
                           const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_fused_unroll2(const int64_t *a, const int64_t *b, const int64_t *c,
                              const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_fused_unroll4(const int64_t *a, const int64_t *b, const int64_t *c,
                              const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_aligned_tiled(const int64_t *a, const int64_t *b, const int64_t *c,
                              const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_unaligned_untiled(const int64_t *a, const int64_t *b, const int64_t *c,
                                  const uint8_t *bv, int64_t *out, size_t n);

/* ISA kernels live in separate TUs compiled with strict per-ISA flags
 * (see c_kernels.py). Runtime skip uses hw_kernel_supported() = CPUID+XGETBV. */
KernelResult hw_avx2(const int64_t *a, const int64_t *b, const int64_t *c,
                     const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_avx512f(const int64_t *a, const int64_t *b, const int64_t *c,
                        const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_avx512vl_bw_dq(const int64_t *a, const int64_t *b, const int64_t *c,
                               const uint8_t *bv, int64_t *out, size_t n);
KernelResult hw_avx512_vbmi2(const int64_t *a, const int64_t *b, const int64_t *c,
                             const uint8_t *bv, int64_t *out, size_t n);

int hw_kernel_supported(const char *name);
const char *const *hw_kernel_names(void);
kernel_fn hw_kernel_lookup(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* RATTLE_HW_DISPATCH_KERNELS_H */
