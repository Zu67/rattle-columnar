#define _GNU_SOURCE
#include "kernels.h"
#include "inflate.h"

#include <immintrin.h>
#include <limits.h>
#include <string.h>

const char *kernel_isa_name(void) { return "avx512"; }
int kernel_isa_available(void) {
#if defined(__AVX512F__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw");
#else
    return 0;
#endif
}

#if !(defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__AVX512BW__))
size_t kernel_w1(const KernelIn *in, int64_t *out) { (void)in; (void)out; return 0; }
size_t kernel_w2(const KernelIn *in, int64_t *out) { (void)in; (void)out; return 0; }
size_t kernel_w3(const KernelIn *in, int64_t *out) { (void)in; (void)out; return 0; }
size_t kernel_w4(const KernelIn *in, int64_t *out) { (void)in; (void)out; return 0; }
size_t kernel_w5(const KernelIn *in, uint32_t *out, uint64_t *pop) { (void)in; (void)out; (void)pop; return 0; }
size_t kernel_w6(const KernelIn *in, int64_t *out, const char *inf) { (void)in; (void)out; (void)inf; return 0; }
#else

static inline __m512i horner8(__m512i va, __m512i vb) {
    const __m512i three = _mm512_set1_epi64(3);
    const __m512i five = _mm512_set1_epi64(5);
    const __m512i seven = _mm512_set1_epi64(7);
    __m512i t = _mm512_mullo_epi64(va, three);
    t = _mm512_add_epi64(t, five);
    t = _mm512_mullo_epi64(t, va);
    t = _mm512_add_epi64(t, seven);
    t = _mm512_mullo_epi64(t, va);
    return _mm512_add_epi64(t, vb);
}

size_t kernel_w1(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const int64_t *restrict b = in->b;
    const size_t n = in->n;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i a0 = _mm512_load_si512(a + i);
        __m512i a1 = _mm512_load_si512(a + i + 8);
        __m512i a2 = _mm512_load_si512(a + i + 16);
        __m512i a3 = _mm512_load_si512(a + i + 24);
        __m512i b0 = _mm512_load_si512(b + i);
        __m512i b1 = _mm512_load_si512(b + i + 8);
        __m512i b2 = _mm512_load_si512(b + i + 16);
        __m512i b3 = _mm512_load_si512(b + i + 24);
        _mm512_store_si512(out + i, horner8(a0, b0));
        _mm512_store_si512(out + i + 8, horner8(a1, b1));
        _mm512_store_si512(out + i + 16, horner8(a2, b2));
        _mm512_store_si512(out + i + 24, horner8(a3, b3));
    }
    for (; i + 8 <= n; i += 8) {
        _mm512_store_si512(out + i, horner8(_mm512_load_si512(a + i), _mm512_load_si512(b + i)));
    }
    for (; i < n; i++) {
        uint64_t x = (uint64_t)a[i];
        out[i] = (int64_t)(((x * 3ULL + 5ULL) * x + 7ULL) * x + (uint64_t)b[i]);
    }
    return n;
}

size_t kernel_w2(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const uint8_t *restrict valid = in->valid;
    const __m512i vlo = _mm512_set1_epi64(in->lo);
    const __m512i vhi = _mm512_set1_epi64(in->hi);
    size_t w = 0;
    size_t i = 0;
    const size_t n = in->n;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_load_si512(a + i);
        __mmask8 m = _mm512_cmpgt_epi64_mask(va, vlo)
                   & _mm512_cmplt_epi64_mask(va, vhi)
                   & (__mmask8)valid[i >> 3];
        _mm512_mask_compressstoreu_epi64(out + w, m, va);
        w += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        int keep = rtnb_bit_valid(valid, i) & (ai > in->lo) & (ai < in->hi);
        out[w] = ai;
        w += (size_t)keep;
    }
    return w;
}

size_t kernel_w3(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const int64_t *restrict b = in->b;
    const uint8_t *restrict valid = in->valid;
    const __m512i vth = _mm512_set1_epi64(in->thresh);
    const __m512i three = _mm512_set1_epi64(3);
    const size_t n = in->n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_load_si512(a + i);
        __m512i vb = _mm512_load_si512(b + i);
        __mmask8 m = _mm512_cmpgt_epi64_mask(va, vth) & (__mmask8)valid[i >> 3];
        __m512i proj = _mm512_add_epi64(_mm512_mullo_epi64(va, three), vb);
        /* masked select: keep ? proj : 0 */
        _mm512_store_si512(out + i, _mm512_maskz_mov_epi64(m, proj));
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        int keep = rtnb_bit_valid(valid, i) & (ai > in->thresh);
        uint64_t proj = (uint64_t)ai * 3ULL + (uint64_t)b[i];
        out[i] = (int64_t)(proj & (uint64_t)(-(int64_t)keep));
    }
    return n;
}

size_t kernel_w4(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const uint8_t *restrict valid = in->valid;
    const __m512i vth = _mm512_set1_epi64(in->thresh);
    __m512i vsum = _mm512_setzero_si512();
    __m512i vmin = _mm512_set1_epi64(INT64_MAX);
    __m512i vmax = _mm512_set1_epi64(INT64_MIN);
    uint64_t count = 0;
    size_t i = 0;
    const size_t n = in->n;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_load_si512(a + i);
        __mmask8 m = _mm512_cmpgt_epi64_mask(va, vth) & (__mmask8)valid[i >> 3];
        vsum = _mm512_mask_add_epi64(vsum, m, vsum, va);
        vmin = _mm512_mask_min_epi64(vmin, m, vmin, va);
        vmax = _mm512_mask_max_epi64(vmax, m, vmax, va);
        count += (uint64_t)__builtin_popcount((unsigned)m);
    }
    uint64_t sum = (uint64_t)_mm512_reduce_add_epi64(vsum);
    int64_t mn = _mm512_reduce_min_epi64(vmin);
    int64_t mx = _mm512_reduce_max_epi64(vmax);
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (rtnb_bit_valid(valid, i) && ai > in->thresh) {
            sum += (uint64_t)ai;
            count++;
            if (ai < mn) mn = ai;
            if (ai > mx) mx = ai;
        }
    }
    if (count == 0) {
        mn = INT64_MAX;
        mx = INT64_MIN;
    }
    out[0] = (int64_t)sum;
    out[1] = mn;
    out[2] = mx;
    out[3] = (int64_t)count;
    return 4;
}

size_t kernel_w5(const KernelIn *in, uint32_t *restrict out, uint64_t *popcount) {
    const size_t n = in->n;
    const size_t nbytes = rtnb_valid_nbytes(n);
    uint64_t pop = 0;
    size_t i = 0;
#if defined(__AVX512VPOPCNTDQ__)
    for (; i + 64 <= nbytes; i += 64) {
        __m512i v = _mm512_loadu_si512(in->valid + i);
        __m512i c = _mm512_popcnt_epi64(v);
        pop += (uint64_t)_mm512_reduce_add_epi64(c);
    }
#endif
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t w;
        memcpy(&w, in->valid + i, 8);
        pop += (uint64_t)__builtin_popcountll(w);
    }
    for (; i < nbytes; i++) pop += (uint64_t)__builtin_popcount((unsigned)in->valid[i]);
    size_t spare = nbytes * 8 - n;
    if (spare) {
        uint8_t last = in->valid[nbytes - 1];
        uint8_t mask = (uint8_t)((1u << (8 - spare)) - 1u);
        pop -= (uint64_t)__builtin_popcount((unsigned)(last & (uint8_t)~mask));
    }
    *popcount = pop;

    uint32_t *tmp = (uint32_t *)rtnb_alloc64(n * 4);
    if (!tmp) return 0;
    size_t groups = n >> 2;
    size_t g = 0;
    for (; g + 4 <= groups; g += 4) {
        /* 4 groups = 16 values = 20 packed bytes. Scalar-but-unrolled unpack
           (5-byte stride resists a clean AVX-512 gather); compaction is SIMD. */
        for (int k = 0; k < 4; k++) {
            size_t bi = (g + (size_t)k) * 5, vi = (g + (size_t)k) << 2;
            uint32_t b0 = in->packed[bi], b1 = in->packed[bi + 1], b2 = in->packed[bi + 2];
            uint32_t b3 = in->packed[bi + 3], b4 = in->packed[bi + 4];
            tmp[vi]     = b0 | ((b1 & 0x03) << 8);
            tmp[vi + 1] = (b1 >> 2) | ((b2 & 0x0F) << 6);
            tmp[vi + 2] = (b2 >> 4) | ((b3 & 0x3F) << 4);
            tmp[vi + 3] = (b3 >> 6) | (b4 << 2);
        }
    }
    for (; g < groups; g++) {
        size_t bi = g * 5, vi = g << 2;
        uint32_t b0 = in->packed[bi], b1 = in->packed[bi + 1], b2 = in->packed[bi + 2];
        uint32_t b3 = in->packed[bi + 3], b4 = in->packed[bi + 4];
        tmp[vi]     = b0 | ((b1 & 0x03) << 8);
        tmp[vi + 1] = (b1 >> 2) | ((b2 & 0x0F) << 6);
        tmp[vi + 2] = (b2 >> 4) | ((b3 & 0x3F) << 4);
        tmp[vi + 3] = (b3 >> 6) | (b4 << 2);
    }

    size_t w = 0;
    size_t r = 0;
    for (; r + 16 <= n; r += 16) {
        __m512i v = _mm512_load_si512(tmp + r);
        /* 16 validity bits: two bytes. */
        uint16_t bits;
        memcpy(&bits, in->valid + (r >> 3), 2);
        __mmask16 m = (__mmask16)bits;
        _mm512_mask_compressstoreu_epi32(out + w, m, v);
        w += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; r < n; r++) {
        int keep = rtnb_bit_valid(in->valid, r);
        out[w] = tmp[r];
        w += (size_t)keep;
    }
    rtnb_free64(tmp);
    return w;
}

static size_t filter_project_page_avx512(
    const uint8_t *page, size_t page_rows, int64_t thresh, int64_t *out, size_t w
) {
    const int64_t *a = (const int64_t *)page;
    const int64_t *b = (const int64_t *)(page + page_rows * 8);
    const uint8_t *valid = page + page_rows * 24;
    const __m512i vth = _mm512_set1_epi64(thresh);
    const __m512i three = _mm512_set1_epi64(3);
    size_t i = 0;
    for (; i + 8 <= page_rows; i += 8) {
        __m512i va = _mm512_loadu_si512(a + i);
        __mmask8 m = _mm512_cmpgt_epi64_mask(va, vth) & (__mmask8)valid[i >> 3];
        if (m) {
            __m512i vb = _mm512_loadu_si512(b + i);
            __m512i proj = _mm512_add_epi64(_mm512_mullo_epi64(va, three), vb);
            _mm512_mask_compressstoreu_epi64(out + w, m, proj);
            w += (size_t)__builtin_popcount((unsigned)m);
        }
    }
    for (; i < page_rows; i++) {
        int64_t ai = a[i];
        if (rtnb_bit_valid(valid, i) && ai > thresh)
            out[w++] = (int64_t)((uint64_t)ai * 3ULL + (uint64_t)b[i]);
    }
    return w;
}

size_t kernel_w6(const KernelIn *in, int64_t *restrict out, const char *inflater) {
    const uint32_t page_rows = in->page_rows;
    const size_t pb = rtnb_page_bytes(page_rows);
    uint8_t *scratch = (uint8_t *)rtnb_alloc64(pb);
    if (!scratch) return 0;
    size_t pos = 0, w = 0;
    const uint8_t *stream = in->zlib;
    for (uint32_t p = 0; p < in->n_pages; p++) {
        if (pos + 4 > in->zlib_len) break;
        uint32_t clen;
        memcpy(&clen, stream + pos, 4);
        pos += 4;
        if (pos + clen > in->zlib_len) break;
        if (inflate_page(inflater, stream + pos, clen, scratch, pb) != 0) {
            rtnb_free64(scratch);
            return 0;
        }
        pos += clen;
        w = filter_project_page_avx512(scratch, page_rows, in->thresh, out, w);
    }
    rtnb_free64(scratch);
    return w;
}

#endif
