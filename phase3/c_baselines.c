#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int64_t wrap_proj(int64_t ai, int64_t bi) {
    return (int64_t)((uint64_t)ai * 3ULL + (uint64_t)bi);
}

/* 1 & 2. Plain C loop: compiled with -fno-tree-vectorize (c_scalar_novec)
 *        or with -O3 -march=native (c_autovec). */
size_t c_fused_plain(
    const int64_t *restrict a,
    const int64_t *restrict b,
    const int64_t *restrict c,
    const uint8_t *restrict bv,
    int64_t *restrict out,
    size_t n
) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int64_t ci = c[i];
        if (ai > 100 && ci < 500 && ((bv[i >> 3] >> (i & 7)) & 1)) {
            out[w++] = wrap_proj(ai, b[i]);
        }
    }
    return w;
}

/* 3. Hand-tuned C AVX2: _mm256_cmpgt_epi64 + _mm256_movemask_pd + ctz compaction */
size_t c_hand_avx2(
    const int64_t *restrict a,
    const int64_t *restrict b,
    const int64_t *restrict c,
    const uint8_t *restrict bv,
    int64_t *restrict out,
    size_t n
) {
    const __m256i v100 = _mm256_set1_epi64x(100);
    const __m256i v500 = _mm256_set1_epi64x(500);
    size_t w = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i c0 = _mm256_loadu_si256((const __m256i *)(c + i));
        __m256i m0 = _mm256_and_si256(_mm256_cmpgt_epi64(a0, v100), _mm256_cmpgt_epi64(v500, c0));
        unsigned lo = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(m0));

        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + i + 4));
        __m256i c1 = _mm256_loadu_si256((const __m256i *)(c + i + 4));
        __m256i m1 = _mm256_and_si256(_mm256_cmpgt_epi64(a1, v100), _mm256_cmpgt_epi64(v500, c1));
        unsigned hi = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(m1));

        unsigned mask = (lo | (hi << 4)) & (unsigned)bv[i >> 3];
        while (mask) {
            unsigned bit = (unsigned)__builtin_ctz(mask);
            out[w++] = wrap_proj(a[i + bit], b[i + bit]);
            mask &= mask - 1;
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (ai > 100 && c[i] < 500 && ((bv[i >> 3] >> (i & 7)) & 1)) {
            out[w++] = wrap_proj(ai, b[i]);
        }
    }
    return w;
}

/* 4. Hand-tuned C AVX-512: _mm512_cmpgt_epi64_mask + _mm512_cmplt_epi64_mask + hardware vpcompressq */
size_t c_hand_avx512(
    const int64_t *restrict a,
    const int64_t *restrict b,
    const int64_t *restrict c,
    const uint8_t *restrict bv,
    int64_t *restrict out,
    size_t n
) {
    const __m512i v100 = _mm512_set1_epi64(100);
    const __m512i v500 = _mm512_set1_epi64(500);
    size_t w = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vc = _mm512_loadu_si512((const void *)(c + i));
        __mmask8 m = _mm512_cmpgt_epi64_mask(va, v100)
                   & _mm512_cmplt_epi64_mask(vc, v500)
                   & (__mmask8)bv[i >> 3];
        if (m) {
            __m512i vb = _mm512_loadu_si512((const void *)(b + i));
            /* 3*a + b = (a << 1) + a + b */
            __m512i v3a = _mm512_add_epi64(_mm512_slli_epi64(va, 1), va);
            __m512i vres = _mm512_add_epi64(v3a, vb);
            _mm512_mask_compressstoreu_epi64(out + w, m, vres);
            w += (size_t)__builtin_popcount((unsigned)m);
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i];
        if (ai > 100 && c[i] < 500 && ((bv[i >> 3] >> (i & 7)) & 1)) {
            out[w++] = wrap_proj(ai, b[i]);
        }
    }
    return w;
}

/* 5a. Dictionary decode helper */
void c_dict_decode(const int64_t *restrict dict_a, const uint32_t *restrict codes_a, int64_t *restrict decoded_a, size_t n) {
    for (size_t i = 0; i < n; i++) {
        decoded_a[i] = dict_a[codes_a[i]];
    }
}

/* 5b. Dictionary decode-then-filter (allocates/writes decoded_a then runs AVX-512 filter+project) */
size_t c_dict_decode_then_filter(
    const int64_t *restrict dict_a,
    size_t dlen,
    const uint32_t *restrict codes_a,
    const int64_t *restrict b,
    const int64_t *restrict c,
    const uint8_t *restrict bv,
    int64_t *restrict decoded_a,
    int64_t *restrict out,
    size_t n
) {
    (void)dlen;
    c_dict_decode(dict_a, codes_a, decoded_a, n);
    return c_hand_avx512(decoded_a, b, c, bv, out, n);
}

/* 5c. Direct dictionary filter+project (no decoded a materialization) */
size_t c_dict_direct(
    const int64_t *restrict dict_a,
    size_t dlen,
    uint8_t *restrict dict_pass,
    const uint32_t *restrict codes_a,
    const int64_t *restrict b,
    const int64_t *restrict c,
    const uint8_t *restrict bv,
    int64_t *restrict out,
    size_t n
) {
    for (size_t d = 0; d < dlen; d++) {
        dict_pass[d] = (dict_a[d] > 100) ? 1 : 0;
    }
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t code = codes_a[i];
        if (dict_pass[code] && c[i] < 500 && ((bv[i >> 3] >> (i & 7)) & 1)) {
            out[w++] = wrap_proj(dict_a[code], b[i]);
        }
    }
    return w;
}

/* 6a. RLE decode helper */
void c_rle_decode(const int64_t *restrict run_vals, const uint32_t *restrict run_lens, size_t n_runs, int64_t *restrict decoded_a) {
    size_t row = 0;
    for (size_t r = 0; r < n_runs; r++) {
        int64_t v = run_vals[r];
        uint32_t rl = run_lens[r];
        for (uint32_t k = 0; k < rl; k++) {
            decoded_a[row + k] = v;
        }
        row += rl;
    }
}

/* 6b. RLE decode-then-filter */
size_t c_rle_decode_then_filter(
    const int64_t *restrict run_vals,
    const uint32_t *restrict run_lens,
    size_t n_runs,
    const int64_t *restrict b,
    const int64_t *restrict c,
    const uint8_t *restrict bv,
    int64_t *restrict decoded_a,
    int64_t *restrict out,
    size_t n
) {
    c_rle_decode(run_vals, run_lens, n_runs, decoded_a);
    return c_hand_avx512(decoded_a, b, c, bv, out, n);
}

/* 6c. Direct RLE filter+project: O(1) failing-run skip + hoisted val*3 */
size_t c_rle_direct(
    const int64_t *restrict run_vals,
    const uint32_t *restrict run_lens,
    size_t n_runs,
    const int64_t *restrict b,
    const int64_t *restrict c,
    const uint8_t *restrict bv,
    int64_t *restrict out,
    size_t n
) {
    (void)n;
    size_t w = 0;
    size_t row = 0;
    for (size_t r = 0; r < n_runs; r++) {
        int64_t val = run_vals[r];
        size_t rlen = (size_t)run_lens[r];
        if (val > 100) {
            uint64_t val3 = (uint64_t)val * 3ULL;
            for (size_t k = 0; k < rlen; k++) {
                size_t idx = row + k;
                if (c[idx] < 500 && ((bv[idx >> 3] >> (idx & 7)) & 1)) {
                    out[w++] = (int64_t)(val3 + (uint64_t)b[idx]);
                }
            }
        }
        row += rlen;
    }
    return w;
}


/* Deterministic PCG64 (XSL-RR-128/64) for fast non-periodic signed benchmark datasets */
typedef struct { __uint128_t state; __uint128_t inc; } pcg64_t;
static inline uint64_t pcg64_next(pcg64_t *rng) {
    rng->state = rng->state * (((__uint128_t)2549297995355413924ULL << 64) | 4865540595714422341ULL) + rng->inc;
    uint64_t xorshifted = (uint64_t)(((rng->state >> 64) ^ rng->state));
    unsigned rot = (unsigned)(rng->state >> 122);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 63));
}
static inline void pcg64_seed(pcg64_t *rng, uint64_t seed) {
    rng->state = 0;
    rng->inc = ((__uint128_t)(seed | 1ULL) << 1) | 1ULL;
    pcg64_next(rng);
    rng->state += seed;
    pcg64_next(rng);
}

void c_gen_uncomp_pcg64(int64_t *a, int64_t *b, int64_t *c, uint8_t *bv, size_t n, double p_a, double p_c, double p_v, uint64_t seed) {
    pcg64_t rng; pcg64_seed(&rng, seed);
    uint64_t ta = (uint64_t)(p_a * 10000.0);
    uint64_t tc = (uint64_t)(p_c * 10000.0);
    uint64_t tv = (uint64_t)(p_v * 10000.0);
    size_t bm_bytes = (n + 7) / 8;
    memset(bv, 0, bm_bytes);
    for (size_t i = 0; i < n; i++) {
        uint64_t r1 = pcg64_next(&rng), r2 = pcg64_next(&rng), r3 = pcg64_next(&rng), r4 = pcg64_next(&rng);
        if ((r1 % 10000ULL) < ta) a[i] = 101 + (int64_t)((r1 >> 16) % 99899ULL);
        else                      a[i] = -100000 + (int64_t)((r1 >> 16) % 100101ULL);
        b[i] = -500000 + (int64_t)(r2 % 1000000ULL);
        if ((r3 % 10000ULL) < tc) c[i] = -100000 + (int64_t)((r3 >> 16) % 100500ULL);
        else                      c[i] = 500 + (int64_t)((r3 >> 16) % 99500ULL);
        if ((r4 % 10000ULL) < tv) bv[i >> 3] |= (uint8_t)(1U << (i & 7));
    }
}

void c_gen_dict_pcg64(int64_t *dict_a, size_t dlen, uint32_t *codes, int64_t *b, int64_t *c, uint8_t *bv, size_t n, double p_a, double p_c, double p_v, uint64_t seed) {
    pcg64_t rng; pcg64_seed(&rng, seed);
    size_t n_pass = (size_t)(p_a * (double)dlen + 0.5);
    if (n_pass < 1) n_pass = 1;
    if (n_pass > dlen) n_pass = dlen;
    for (size_t d = 0; d < dlen; d++) {
        uint64_t r = pcg64_next(&rng);
        if (d < n_pass) dict_a[d] = 101 + (int64_t)(r % 99899ULL);
        else            dict_a[d] = -100000 + (int64_t)(r % 100101ULL);
    }
    for (size_t d = dlen; d > 1; d--) {
        size_t j = (size_t)(pcg64_next(&rng) % d);
        int64_t tmp = dict_a[d - 1]; dict_a[d - 1] = dict_a[j]; dict_a[j] = tmp;
    }
    uint64_t tc = (uint64_t)(p_c * 10000.0);
    uint64_t tv = (uint64_t)(p_v * 10000.0);
    memset(bv, 0, (n + 7) / 8);
    for (size_t i = 0; i < n; i++) {
        codes[i] = (uint32_t)(pcg64_next(&rng) % dlen);
        b[i] = -500000 + (int64_t)(pcg64_next(&rng) % 1000000ULL);
        uint64_t r3 = pcg64_next(&rng), r4 = pcg64_next(&rng);
        if ((r3 % 10000ULL) < tc) c[i] = -100000 + (int64_t)((r3 >> 16) % 100500ULL);
        else                      c[i] = 500 + (int64_t)((r3 >> 16) % 99500ULL);
        if ((r4 % 10000ULL) < tv) bv[i >> 3] |= (uint8_t)(1U << (i & 7));
    }
}

size_t c_gen_rle_pcg64(int64_t *rvals, uint32_t *rlens, int64_t *b, int64_t *c, uint8_t *bv, size_t n, size_t avg_run, double p_a, double p_c, double p_v, uint64_t seed) {
    pcg64_t rng; pcg64_seed(&rng, seed);
    uint64_t ta = (uint64_t)(p_a * 10000.0);
    uint64_t tc = (uint64_t)(p_c * 10000.0);
    uint64_t tv = (uint64_t)(p_v * 10000.0);
    size_t lo = avg_run / 2; if (lo < 1) lo = 1;
    size_t span = avg_run + 1;
    size_t rem = n, n_runs = 0;
    while (rem > 0) {
        size_t rl = lo + (size_t)(pcg64_next(&rng) % span);
        if (rl > rem) rl = rem;
        uint64_t r = pcg64_next(&rng);
        if ((r % 10000ULL) < ta) rvals[n_runs] = 101 + (int64_t)((r >> 16) % 99899ULL);
        else                     rvals[n_runs] = -100000 + (int64_t)((r >> 16) % 100101ULL);
        rlens[n_runs] = (uint32_t)rl;
        n_runs++;
        rem -= rl;
    }
    memset(bv, 0, (n + 7) / 8);
    for (size_t i = 0; i < n; i++) {
        b[i] = -500000 + (int64_t)(pcg64_next(&rng) % 1000000ULL);
        uint64_t r3 = pcg64_next(&rng), r4 = pcg64_next(&rng);
        if ((r3 % 10000ULL) < tc) c[i] = -100000 + (int64_t)((r3 >> 16) % 100500ULL);
        else                      c[i] = 500 + (int64_t)((r3 >> 16) % 99500ULL);
        if ((r4 % 10000ULL) < tv) bv[i >> 3] |= (uint8_t)(1U << (i & 7));
    }
    return n_runs;
}

#ifdef STANDALONE_RSS_PROBE
static long read_self_vmhwm_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            kb = strtol(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb;
}

/* Standalone probe for like-for-like /proc/self/status VmHWM measurement */
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    size_t n = (size_t)strtoull(argv[1], NULL, 10);
    size_t bm_bytes = (n + 7) / 8;
    int64_t *a = malloc(n * sizeof(int64_t));
    int64_t *b = malloc(n * sizeof(int64_t));
    int64_t *c = malloc(n * sizeof(int64_t));
    uint8_t *bv = malloc(bm_bytes);
    int64_t *out = malloc(n * sizeof(int64_t));
    if (!a || !b || !c || !bv || !out) return 3;
    for (size_t i = 0; i < n; i++) {
        a[i] = (int64_t)((i * 2654435761ULL) % 1000) - 200;
        b[i] = (int64_t)(i & 1023) - 500;
        c[i] = (int64_t)((i * 11400714819323198485ULL) % 2000) - 200;
    }
    memset(bv, 0xFF, bm_bytes);
    size_t w = c_hand_avx512(a, b, c, bv, out, n);
    long vmhwm = read_self_vmhwm_kb();
    printf("{\"rows\":%zu,\"written\":%zu,\"vmhwm_kb\":%ld}\n", n, w, vmhwm);
    free(a); free(b); free(c); free(bv); free(out);
    return 0;
}
#endif
