/* AVX-512F-only 8×i64 kernel.
 * Compile: -O3 -fPIC -fno-lto -mavx2 -mavx512f -mno-avx512vl -mno-avx512bw
 *          -mno-avx512dq -mno-avx512vbmi2
 */
#include "kernels_avx512_core.h"

KernelResult hw_avx512f(const int64_t *a, const int64_t *b, const int64_t *c,
                        const uint8_t *bv, int64_t *out, size_t n) {
    return hw_avx512_core(a, b, c, bv, out, n);
}
