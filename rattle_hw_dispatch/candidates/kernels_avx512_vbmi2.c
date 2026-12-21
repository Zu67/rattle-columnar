/* AVX-512F+VL+BW+DQ+VBMI2 8×i64 kernel.
 * Compile: -O3 -fPIC -fno-lto -mavx2 -mavx512f -mavx512vl -mavx512bw -mavx512dq
 *          -mavx512vbmi2
 */
#include "kernels_avx512_core.h"

KernelResult hw_avx512_vbmi2(const int64_t *a, const int64_t *b, const int64_t *c,
                             const uint8_t *bv, int64_t *out, size_t n) {
    return hw_avx512_core(a, b, c, bv, out, n);
}
