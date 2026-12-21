"""Shared C preambles for dry-run-ci kernels. Not a spec — bodies still go
through differential vs the locked Python oracle."""

C_PREAMBLE = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

static inline int bitmap_valid(const uint8_t *bm, size_t i) {
    return (int)((bm[i >> 3] >> (i & 7)) & 1u);
}

static inline int checked_mul3_add(int64_t ai, int64_t bi, int64_t *out) {
    int64_t t, r;
    int ovf = 0;
    if (__builtin_mul_overflow(ai, (int64_t)3, &t)) ovf = 1;
    if (__builtin_add_overflow(t, bi, &r)) ovf = 1;
    *out = r;
    return ovf;
}

static inline int checked_mul3_add_sr(int64_t ai, int64_t bi, int64_t *out) {
    int64_t t, t2, r;
    int ovf = 0;
    if (__builtin_add_overflow(ai, ai, &t)) ovf = 1;
    if (__builtin_add_overflow(t, ai, &t2)) ovf = 1;
    if (__builtin_add_overflow(t2, bi, &r)) ovf = 1;
    *out = r;
    return ovf;
}

static inline int checked_mul(int64_t a, int64_t b, int64_t *out) {
    int ovf = __builtin_mul_overflow(a, b, out);
    return ovf ? 1 : 0;
}

static inline int checked_add(int64_t a, int64_t b, int64_t *out) {
    int ovf = __builtin_add_overflow(a, b, out);
    return ovf ? 1 : 0;
}
"""
