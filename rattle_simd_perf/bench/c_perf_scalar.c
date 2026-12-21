/*
 * Branchless scalar C baselines (strictly non-vectorized)
 * Compiled with: gcc -O3 -march=native -fno-tree-vectorize -fno-tree-slp-vectorize -shared -fPIC
 */
#include <stddef.h>
#include <stdint.h>

size_t c_scalar_branchless_i64(const int64_t *restrict a, int64_t thresh, int64_t *restrict out, size_t n) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t x = a[i];
        out[w] = x;
        w += (size_t)(x > thresh);
    }
    return w;
}

size_t c_scalar_branchless_i32(const int32_t *restrict a, int32_t thresh, int32_t *restrict out, size_t n) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t x = a[i];
        out[w] = x;
        w += (size_t)(x > thresh);
    }
    return w;
}
