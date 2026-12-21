#define _GNU_SOURCE
#include "kernels.h"
#include "inflate.h"

#include <immintrin.h>
#include <limits.h>
#include <stdalign.h>
#include <string.h>

const char *kernel_isa_name(void) { return "avx2"; }
int kernel_isa_available(void) {
#if defined(__AVX2__)
    return __builtin_cpu_supports("avx2");
#else
    return 0;
#endif
}

#if !defined(__AVX2__)
size_t kernel_w1(const KernelIn *in, int64_t *out) { (void)in; (void)out; return 0; }
size_t kernel_w2(const KernelIn *in, int64_t *out) { (void)in; (void)out; return 0; }
size_t kernel_w3(const KernelIn *in, int64_t *out) { (void)in; (void)out; return 0; }
size_t kernel_w4(const KernelIn *in, int64_t *out) { (void)in; (void)out; return 0; }
size_t kernel_w5(const KernelIn *in, uint32_t *out, uint64_t *pop) { (void)in; (void)out; (void)pop; return 0; }
size_t kernel_w6(const KernelIn *in, int64_t *out, const char *inf) { (void)in; (void)out; (void)inf; return 0; }
#else

/* AVX2 has no vpminsq/vpmaxsq; emulate with vpcmpgtq + blendv. */
static inline __m256i min_epi64_avx2(__m256i a, __m256i b) {
    return _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(a, b));
}
static inline __m256i max_epi64_avx2(__m256i a, __m256i b) {
    return _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b));
}

/* Wrapping 64x64->64 mul on 4 AVX2 lanes (low 64 bits). */
static inline __m256i mullo_epi64_avx2(__m256i a, __m256i b) {
    __m256i ll = _mm256_mul_epu32(a, b);
    __m256i ah = _mm256_srli_epi64(a, 32);
    __m256i bh = _mm256_srli_epi64(b, 32);
    __m256i lh = _mm256_mul_epu32(a, bh);
    __m256i hl = _mm256_mul_epu32(ah, b);
    __m256i cross = _mm256_add_epi64(lh, hl);
    cross = _mm256_slli_epi64(cross, 32);
    return _mm256_add_epi64(ll, cross);
}

static inline __m256i horner4(__m256i va, __m256i vb) {
    const __m256i three = _mm256_set1_epi64x(3);
    const __m256i five = _mm256_set1_epi64x(5);
    const __m256i seven = _mm256_set1_epi64x(7);
    __m256i t = mullo_epi64_avx2(va, three);
    t = _mm256_add_epi64(t, five);
    t = mullo_epi64_avx2(t, va);
    t = _mm256_add_epi64(t, seven);
    t = mullo_epi64_avx2(t, va);
    return _mm256_add_epi64(t, vb);
}

size_t kernel_w1(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const int64_t *restrict b = in->b;
    const size_t n = in->n;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        /* 4x unroll of 4-wide YMM for ILP */
        __m256i a0 = _mm256_load_si256((const __m256i *)(a + i));
        __m256i a1 = _mm256_load_si256((const __m256i *)(a + i + 4));
        __m256i a2 = _mm256_load_si256((const __m256i *)(a + i + 8));
        __m256i a3 = _mm256_load_si256((const __m256i *)(a + i + 12));
        __m256i b0 = _mm256_load_si256((const __m256i *)(b + i));
        __m256i b1 = _mm256_load_si256((const __m256i *)(b + i + 4));
        __m256i b2 = _mm256_load_si256((const __m256i *)(b + i + 8));
        __m256i b3 = _mm256_load_si256((const __m256i *)(b + i + 12));
        _mm256_store_si256((__m256i *)(out + i), horner4(a0, b0));
        _mm256_store_si256((__m256i *)(out + i + 4), horner4(a1, b1));
        _mm256_store_si256((__m256i *)(out + i + 8), horner4(a2, b2));
        _mm256_store_si256((__m256i *)(out + i + 12), horner4(a3, b3));
    }
    for (; i + 4 <= n; i += 4) {
        __m256i va = _mm256_load_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_load_si256((const __m256i *)(b + i));
        _mm256_store_si256((__m256i *)(out + i), horner4(va, vb));
    }
    for (; i < n; i++) {
        uint64_t x = (uint64_t)a[i];
        out[i] = (int64_t)(((x * 3ULL + 5ULL) * x + 7ULL) * x + (uint64_t)b[i]);
    }
    return n;
}

static inline void compact4(int64_t *out, size_t *w, const int64_t *src, unsigned mask) {
    while (mask) {
        unsigned bit = (unsigned)__builtin_ctz(mask);
        out[(*w)++] = src[bit];
        mask &= mask - 1;
    }
}

size_t kernel_w2(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const uint8_t *restrict valid = in->valid;
    const __m256i vlo = _mm256_set1_epi64x(in->lo);
    const __m256i vhi = _mm256_set1_epi64x(in->hi);
    size_t w = 0;
    size_t i = 0;
    const size_t n = in->n;
    for (; i + 8 <= n; i += 8) {
        /* Two YMM = one validity byte. */
        __m256i a0 = _mm256_load_si256((const __m256i *)(a + i));
        __m256i a1 = _mm256_load_si256((const __m256i *)(a + i + 4));
        __m256i m0 = _mm256_and_si256(_mm256_cmpgt_epi64(a0, vlo), _mm256_cmpgt_epi64(vhi, a0));
        __m256i m1 = _mm256_and_si256(_mm256_cmpgt_epi64(a1, vlo), _mm256_cmpgt_epi64(vhi, a1));
        unsigned lo = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(m0));
        unsigned hi = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(m1));
        unsigned mask = (lo | (hi << 4)) & (unsigned)valid[i >> 3];
        compact4(out, &w, a + i, mask); /* compact4 walks any 8-bit mask */
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (rtnb_bit_valid(valid, i) && ai > in->lo && ai < in->hi) out[w++] = ai;
    }
    return w;
}

size_t kernel_w3(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const int64_t *restrict b = in->b;
    const uint8_t *restrict valid = in->valid;
    const __m256i vth = _mm256_set1_epi64x(in->thresh);
    const __m256i three = _mm256_set1_epi64x(3);
    const size_t n = in->n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        unsigned vb = (unsigned)valid[i >> 3];
        for (int pass = 0; pass < 2; pass++) {
            size_t base = i + (size_t)pass * 4;
            __m256i va = _mm256_load_si256((const __m256i *)(a + base));
            __m256i vbv = _mm256_load_si256((const __m256i *)(b + base));
            __m256i gt = _mm256_cmpgt_epi64(va, vth);
            unsigned m = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(gt));
            m &= (vb >> (pass * 4)) & 0xF;
            /* Expand 4-bit mask to 4 qwords of 0 / all-ones. */
            __m256i k = _mm256_set_epi64x(
                (m & 8) ? -1LL : 0LL,
                (m & 4) ? -1LL : 0LL,
                (m & 2) ? -1LL : 0LL,
                (m & 1) ? -1LL : 0LL
            );
            __m256i proj = _mm256_add_epi64(mullo_epi64_avx2(va, three), vbv);
            _mm256_store_si256((__m256i *)(out + base), _mm256_and_si256(proj, k));
        }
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
    const __m256i vth = _mm256_set1_epi64x(in->thresh);
    __m256i vsum = _mm256_setzero_si256();
    __m256i vmin = _mm256_set1_epi64x(INT64_MAX);
    __m256i vmax = _mm256_set1_epi64x(INT64_MIN);
    uint64_t count = 0;
    size_t i = 0;
    const size_t n = in->n;
    for (; i + 4 <= n; i += 4) {
        __m256i va = _mm256_load_si256((const __m256i *)(a + i));
        __m256i gt = _mm256_cmpgt_epi64(va, vth);
        unsigned m = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(gt));
        unsigned vbits = 0;
        for (int k = 0; k < 4; k++) vbits |= (unsigned)rtnb_bit_valid(valid, i + (size_t)k) << k;
        m &= vbits;
        count += (uint64_t)__builtin_popcount(m);
        __m256i k = _mm256_set_epi64x(
            (m & 8) ? -1LL : 0LL,
            (m & 4) ? -1LL : 0LL,
            (m & 2) ? -1LL : 0LL,
            (m & 1) ? -1LL : 0LL
        );
        vsum = _mm256_add_epi64(vsum, _mm256_and_si256(va, k));
        vmin = _mm256_blendv_epi8(vmin, min_epi64_avx2(vmin, va), k);
        vmax = _mm256_blendv_epi8(vmax, max_epi64_avx2(vmax, va), k);
    }
    alignas(32) int64_t tmp_sum[4], tmp_min[4], tmp_max[4];
    _mm256_store_si256((__m256i *)tmp_sum, vsum);
    _mm256_store_si256((__m256i *)tmp_min, vmin);
    _mm256_store_si256((__m256i *)tmp_max, vmax);
    uint64_t sum = (uint64_t)tmp_sum[0] + (uint64_t)tmp_sum[1] + (uint64_t)tmp_sum[2] + (uint64_t)tmp_sum[3];
    int64_t mn = tmp_min[0], mx = tmp_max[0];
    for (int k = 1; k < 4; k++) {
        if (tmp_min[k] < mn) mn = tmp_min[k];
        if (tmp_max[k] > mx) mx = tmp_max[k];
    }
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
    for (; i + 32 <= nbytes; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(in->valid + i));
        /* SWAR popcount on 32 bytes, then hsum. Lookup via psadbw against a nibble table. */
        const __m256i lut = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
        const __m256i lo_nibble = _mm256_set1_epi8(0x0f);
        __m256i lo = _mm256_and_si256(v, lo_nibble);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), lo_nibble);
        __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        __m256i sad = _mm256_sad_epu8(cnt, _mm256_setzero_si256());
        alignas(32) uint64_t lanes[4];
        _mm256_store_si256((__m256i *)lanes, sad);
        pop += lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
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
    for (size_t g = 0; g < groups; g++) {
        size_t bi = g * 5, vi = g << 2;
        uint32_t b0 = in->packed[bi], b1 = in->packed[bi + 1], b2 = in->packed[bi + 2];
        uint32_t b3 = in->packed[bi + 3], b4 = in->packed[bi + 4];
        tmp[vi]     = b0 | ((b1 & 0x03) << 8);
        tmp[vi + 1] = (b1 >> 2) | ((b2 & 0x0F) << 6);
        tmp[vi + 2] = (b2 >> 4) | ((b3 & 0x3F) << 4);
        tmp[vi + 3] = (b3 >> 6) | (b4 << 2);
    }
    size_t w = 0;
    for (size_t r = 0; r < n; r++) {
        int keep = rtnb_bit_valid(in->valid, r);
        out[w] = tmp[r];
        w += (size_t)keep;
    }
    rtnb_free64(tmp);
    return w;
}

static size_t filter_project_page_avx2(
    const uint8_t *page, size_t page_rows, int64_t thresh, int64_t *out, size_t w
) {
    const int64_t *a = (const int64_t *)page;
    const int64_t *b = (const int64_t *)(page + page_rows * 8);
    const uint8_t *valid = page + page_rows * 24;
    const __m256i vth = _mm256_set1_epi64x(thresh);
    const __m256i three = _mm256_set1_epi64x(3);
    size_t i = 0;
    for (; i + 8 <= page_rows; i += 8) {
        unsigned vb = (unsigned)valid[i >> 3];
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + i + 4));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(b + i + 4));
        unsigned m0 = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(a0, vth)));
        unsigned m1 = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(a1, vth)));
        unsigned mask = (m0 | (m1 << 4)) & vb;
        __m256i p0 = _mm256_add_epi64(mullo_epi64_avx2(a0, three), b0);
        __m256i p1 = _mm256_add_epi64(mullo_epi64_avx2(a1, three), b1);
        alignas(32) int64_t tmp[8];
        _mm256_storeu_si256((__m256i *)tmp, p0);
        _mm256_storeu_si256((__m256i *)(tmp + 4), p1);
        while (mask) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            out[w++] = tmp[bit];
            mask &= mask - 1;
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
        w = filter_project_page_avx2(scratch, page_rows, in->thresh, out, w);
    }
    rtnb_free64(scratch);
    return w;
}

#endif /* __AVX2__ */
