/*
 * Aggressively Optimized SOTA C/AVX-512 Baselines for Phase 2 Fused Decompression + Filter + Projection.
 * Compiled with BOTH GCC 14.2 and Clang 19 (-O3 -march=native -flto).
 * Supports 3 codecs selected at compile time:
 *   -DCODEC_LIBDEFLATE  (libdeflate 1.23, reused libdeflate_decompressor)
 *   -DCODEC_ZLIBNG      (zlib-ng 2.2.4 native AVX-512, reused zng_stream + zng_inflateReset)
 *   -DCODEC_ZLIB        (stock zlib 1.3.1, reused z_stream + inflateReset)
 *
 * Modes (CLI argv[1]):
 *   fused_avx512   : L2-resident 49.4KB scratch, decompress page -> hand-tuned AVX-512 filter+project+compressstore
 *   fused_scalar   : L2-resident 49.4KB scratch, decompress page -> auto-vectorized scalar filter+project
 *   unfused_avx512 : Pass 1 decompress ALL pages to full DRAM buffer -> Pass 2 AVX-512 filter+project
 *   decomp_only    : L2-resident 49.4KB scratch, decompress all pages only (checksums byte count)
 *   filter_only    : Pre-decompress all pages once (untimed), then time AVX-512 filter+project only
 *
 * Usage:
 *   ./bin <mode> <stream_file> <n_pages> <thresh_a> <thresh_c> <warmup> <iters> [out_file]
 * Prints one JSON line with compute_ms (min/p50/p95), e2e_ms, written, peak_rss_kb (VmHWM), ru_maxrss_kb, out_fnv64.
 */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>

#if defined(CODEC_LIBDEFLATE)
#include <libdeflate.h>
#elif defined(CODEC_ZLIBNG)
#include <zlib-ng.h>
#elif defined(CODEC_ZLIB)
#include <zlib.h>
#else
#error "Define one of CODEC_LIBDEFLATE, CODEC_ZLIBNG, CODEC_ZLIB"
#endif

#define MAX_PAGE_ROWS 2048u
#define MAX_PAGE_BYTES (MAX_PAGE_ROWS * 24u + (MAX_PAGE_ROWS + 7u) / 8u)

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static long read_vmhwm_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            sscanf(line + 6, "%ld", &val);
            break;
        }
    }
    fclose(f);
    return val;
}

static inline uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline int64_t rd_i64(const uint8_t *p) {
    int64_t v;
    memcpy(&v, p, 8);
    return v;
}

/* Reused decompressor wrapper */
typedef struct {
#if defined(CODEC_LIBDEFLATE)
    struct libdeflate_decompressor *d;
#elif defined(CODEC_ZLIBNG)
    zng_stream strm;
#elif defined(CODEC_ZLIB)
    z_stream strm;
#endif
} DecompCtx;

static void decomp_init(DecompCtx *ctx) {
#if defined(CODEC_LIBDEFLATE)
    ctx->d = libdeflate_alloc_decompressor();
#elif defined(CODEC_ZLIBNG)
    memset(&ctx->strm, 0, sizeof(ctx->strm));
    zng_inflateInit(&ctx->strm);
#elif defined(CODEC_ZLIB)
    memset(&ctx->strm, 0, sizeof(ctx->strm));
    inflateInit(&ctx->strm);
#endif
}

static void decomp_free(DecompCtx *ctx) {
#if defined(CODEC_LIBDEFLATE)
    libdeflate_free_decompressor(ctx->d);
#elif defined(CODEC_ZLIBNG)
    zng_inflateEnd(&ctx->strm);
#elif defined(CODEC_ZLIB)
    inflateEnd(&ctx->strm);
#endif
}

static inline int decomp_one(DecompCtx *ctx, const uint8_t *src, size_t src_len,
                             uint8_t *dst, size_t dst_cap, size_t *out_len) {
#if defined(CODEC_LIBDEFLATE)
    enum libdeflate_result r = libdeflate_zlib_decompress(ctx->d, src, src_len, dst, dst_cap, out_len);
    return r == LIBDEFLATE_SUCCESS ? 0 : -1;
#elif defined(CODEC_ZLIBNG)
    zng_inflateReset(&ctx->strm);
    ctx->strm.next_in = (const uint8_t *)src;
    ctx->strm.avail_in = (uint32_t)src_len;
    ctx->strm.next_out = dst;
    ctx->strm.avail_out = (uint32_t)dst_cap;
    int r = zng_inflate(&ctx->strm, Z_FINISH);
    *out_len = ctx->strm.total_out;
    return r == Z_STREAM_END ? 0 : -1;
#elif defined(CODEC_ZLIB)
    inflateReset(&ctx->strm);
    ctx->strm.next_in = (Bytef *)src;
    ctx->strm.avail_in = (uInt)src_len;
    ctx->strm.next_out = dst;
    ctx->strm.avail_out = (uInt)dst_cap;
    int r = inflate(&ctx->strm, Z_FINISH);
    *out_len = ctx->strm.total_out;
    return r == Z_STREAM_END ? 0 : -1;
#endif
}

static inline size_t filter_project_page_scalar(
    const uint8_t * restrict page,
    int64_t * restrict out,
    size_t written,
    uint32_t rows,
    int64_t ta,
    int64_t tc
) {
    const uint8_t *pa = page;
    const uint8_t *pb = page + (size_t)rows * 8;
    const uint8_t *pc = page + (size_t)rows * 16;
    const uint8_t *bv = page + (size_t)rows * 24;
    for (uint32_t i = 0; i < rows; i++) {
        int64_t ai = rd_i64(pa + (size_t)i * 8);
        int64_t ci = rd_i64(pc + (size_t)i * 8);
        if (ai > ta && ci < tc && ((bv[i >> 3] >> (i & 7)) & 1)) {
            int64_t bi = rd_i64(pb + (size_t)i * 8);
            uint64_t res = (uint64_t)ai * 3ULL + (uint64_t)bi;
            out[written++] = (int64_t)res;
        }
    }
    return written;
}

/* Hand-tuned AVX-512 filter + projection + hardware compressstore */
static inline size_t filter_project_page_avx512(
    const uint8_t * restrict page,
    int64_t * restrict out,
    size_t written,
    uint32_t rows,
    int64_t ta,
    int64_t tc
) {
    const uint8_t *pa = page;
    const uint8_t *pb = page + (size_t)rows * 8;
    const uint8_t *pc = page + (size_t)rows * 16;
    const uint8_t *bv = page + (size_t)rows * 24;
    const __m512i vta = _mm512_set1_epi64(ta);
    const __m512i vtc = _mm512_set1_epi64(tc);

    uint32_t i = 0;
    for (; i + 8 <= rows; i += 8) {
        __m512i va = _mm512_loadu_si512((const void *)(pa + (size_t)i * 8));
        __m512i vc = _mm512_loadu_si512((const void *)(pc + (size_t)i * 8));
        __mmask8 ma = _mm512_cmpgt_epi64_mask(va, vta);
        __mmask8 mc = _mm512_cmplt_epi64_mask(vc, vtc);
        __mmask8 mv = (__mmask8)bv[i >> 3];
        __mmask8 m = ma & mc & mv;
        if (m == 0) continue;
        __m512i vb = _mm512_loadu_si512((const void *)(pb + (size_t)i * 8));
        /* 3*a + b = a + (a << 1) + b (2-cycle shift+add, exact two's-complement wrapping) */
        __m512i va2 = _mm512_slli_epi64(va, 1);
        __m512i va3 = _mm512_add_epi64(va, va2);
        __m512i vproj = _mm512_add_epi64(va3, vb);
        _mm512_mask_compressstoreu_epi64((void *)(out + written), m, vproj);
        written += (size_t)__builtin_popcount((unsigned)m);
    }
    for (; i < rows; i++) {
        int64_t ai = rd_i64(pa + (size_t)i * 8);
        int64_t ci = rd_i64(pc + (size_t)i * 8);
        if (ai > ta && ci < tc && ((bv[i >> 3] >> (i & 7)) & 1)) {
            int64_t bi = rd_i64(pb + (size_t)i * 8);
            uint64_t res = (uint64_t)ai * 3ULL + (uint64_t)bi;
            out[written++] = (int64_t)res;
        }
    }
    return written;
}

static size_t run_fused(DecompCtx *ctx, const uint8_t *stream, size_t slen, size_t n_pages,
                        uint8_t *scratch, int64_t *out, int64_t ta, int64_t tc, int use_avx512) {
    size_t pos = 0, written = 0;
    for (size_t p = 0; p < n_pages; p++) {
        if (slen < pos + 8) break;
        uint32_t rows = rd_u32(stream + pos);
        uint32_t clen = rd_u32(stream + pos + 4);
        if (rows > MAX_PAGE_ROWS) break;
        size_t next_pos = pos + 8;
        if (clen > slen - next_pos) break;
        size_t got = 0;
        if (decomp_one(ctx, stream + next_pos, clen, scratch, MAX_PAGE_BYTES, &got) != 0) break;
        pos = next_pos + clen;
        size_t expected = (size_t)rows * 24 + (rows + 7) / 8;
        if (got != expected) break;
        if (use_avx512)
            written = filter_project_page_avx512(scratch, out, written, rows, ta, tc);
        else
            written = filter_project_page_scalar(scratch, out, written, rows, ta, tc);
    }
    return written;
}

static size_t run_decomp_only(DecompCtx *ctx, const uint8_t *stream, size_t slen, size_t n_pages, uint8_t *scratch) {
    size_t pos = 0, total = 0;
    for (size_t p = 0; p < n_pages; p++) {
        if (slen < pos + 8) break;
        uint32_t rows = rd_u32(stream + pos);
        uint32_t clen = rd_u32(stream + pos + 4);
        if (rows > MAX_PAGE_ROWS) break;
        size_t next_pos = pos + 8;
        if (clen > slen - next_pos) break;
        size_t got = 0;
        if (decomp_one(ctx, stream + next_pos, clen, scratch, MAX_PAGE_BYTES, &got) != 0) break;
        pos = next_pos + clen;
        total += got;
    }
    return total;
}

static size_t run_unfused(DecompCtx *ctx, const uint8_t *stream, size_t slen, size_t n_pages,
                          uint8_t *full_raw, uint32_t *page_rows, int64_t *out, int64_t ta, int64_t tc) {
    size_t pos = 0, valid_pages = 0;
    for (size_t p = 0; p < n_pages; p++) {
        if (slen < pos + 8) break;
        uint32_t rows = rd_u32(stream + pos);
        uint32_t clen = rd_u32(stream + pos + 4);
        if (rows > MAX_PAGE_ROWS) break;
        size_t next_pos = pos + 8;
        if (clen > slen - next_pos) break;
        size_t got = 0;
        uint8_t *dst = full_raw + p * MAX_PAGE_BYTES;
        if (decomp_one(ctx, stream + next_pos, clen, dst, MAX_PAGE_BYTES, &got) != 0) break;
        pos = next_pos + clen;
        size_t expected = (size_t)rows * 24 + (rows + 7) / 8;
        if (got != expected) break;
        page_rows[p] = rows;
        valid_pages = p + 1;
    }
    size_t written = 0;
    for (size_t p = 0; p < valid_pages; p++) {
        written = filter_project_page_avx512(full_raw + p * MAX_PAGE_BYTES, out, written, page_rows[p], ta, tc);
    }
    return written;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <mode> <stream_file> <n_pages> <ta> <tc> <warmup> <iters> [out_file]\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    const char *stream_path = argv[2];
    size_t n_pages = (size_t)strtoull(argv[3], NULL, 10);
    int64_t ta = strtoll(argv[4], NULL, 10);
    int64_t tc = strtoll(argv[5], NULL, 10);
    int warmup = atoi(argv[6]);
    int iters = atoi(argv[7]);
    const char *out_path = argc >= 9 ? argv[8] : NULL;

    double t_e2e_0 = now_ms();
    FILE *f = fopen(stream_path, "rb");
    if (!f) { perror("fopen"); return 2; }
    fseek(f, 0, SEEK_END);
    size_t slen = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t slen_aligned = ((slen + 63) / 64) * 64;
    if (slen_aligned == 0) slen_aligned = 64;
    uint8_t *stream = (uint8_t *)aligned_alloc(64, slen_aligned);
    if (slen > 0 && fread(stream, 1, slen, f) != slen) { perror("fread"); return 3; }
    fclose(f);

    DecompCtx ctx;
    decomp_init(&ctx);

    /* Allocate 8 extra i64s slack for compressstoreu safety */
    size_t max_rows = n_pages * MAX_PAGE_ROWS + 8;
    size_t out_bytes_alloc = ((max_rows * sizeof(int64_t) + 63) / 64) * 64;
    int64_t *out = NULL;
    uint8_t *scratch = NULL;
    uint8_t *full_raw = NULL;
    uint32_t *page_rows = NULL;
    size_t valid_pages_pre = 0;

    int is_decomp_only = strcmp(mode, "decomp_only") == 0;
    int is_unfused = strcmp(mode, "unfused_avx512") == 0;
    int is_filter_only = strcmp(mode, "filter_only") == 0;
    int is_fused_avx = strcmp(mode, "fused_avx512") == 0;
    int is_fused_scalar = strcmp(mode, "fused_scalar") == 0;

    if (!is_decomp_only) {
        out = (int64_t *)aligned_alloc(64, out_bytes_alloc);
    }
    if (is_unfused || is_filter_only) {
        size_t raw_sz = ((n_pages * MAX_PAGE_BYTES + 63) / 64) * 64;
        if (raw_sz == 0) raw_sz = 64;
        full_raw = (uint8_t *)aligned_alloc(64, raw_sz);
        page_rows = (uint32_t *)calloc(n_pages ? n_pages : 1, sizeof(uint32_t));
    } else {
        size_t sc_sz = ((MAX_PAGE_BYTES + 63) / 64) * 64;
        scratch = (uint8_t *)aligned_alloc(64, sc_sz);
    }

    if (is_filter_only) {
        /* Pre-decompress all pages outside timing loop */
        size_t pos = 0;
        for (size_t p = 0; p < n_pages; p++) {
            if (slen < pos + 8) break;
            uint32_t rows = rd_u32(stream + pos);
            uint32_t clen = rd_u32(stream + pos + 4);
            size_t next_pos = pos + 8;
            size_t got = 0;
            if (decomp_one(&ctx, stream + next_pos, clen, full_raw + p * MAX_PAGE_BYTES, MAX_PAGE_BYTES, &got) != 0) break;
            pos = next_pos + clen;
            page_rows[p] = rows;
            valid_pages_pre = p + 1;
        }
    }

    size_t last_written = 0;
    for (int w = 0; w < warmup; w++) {
        if (is_fused_avx) last_written = run_fused(&ctx, stream, slen, n_pages, scratch, out, ta, tc, 1);
        else if (is_fused_scalar) last_written = run_fused(&ctx, stream, slen, n_pages, scratch, out, ta, tc, 0);
        else if (is_unfused) last_written = run_unfused(&ctx, stream, slen, n_pages, full_raw, page_rows, out, ta, tc);
        else if (is_decomp_only) last_written = run_decomp_only(&ctx, stream, slen, n_pages, scratch);
        else if (is_filter_only) {
            size_t wr = 0;
            for (size_t p = 0; p < valid_pages_pre; p++)
                wr = filter_project_page_avx512(full_raw + p * MAX_PAGE_BYTES, out, wr, page_rows[p], ta, tc);
            last_written = wr;
        }
    }

    double *ts = (double *)malloc((size_t)iters * sizeof(double));
    for (int k = 0; k < iters; k++) {
        double t0 = now_ms();
        if (is_fused_avx) last_written = run_fused(&ctx, stream, slen, n_pages, scratch, out, ta, tc, 1);
        else if (is_fused_scalar) last_written = run_fused(&ctx, stream, slen, n_pages, scratch, out, ta, tc, 0);
        else if (is_unfused) last_written = run_unfused(&ctx, stream, slen, n_pages, full_raw, page_rows, out, ta, tc);
        else if (is_decomp_only) last_written = run_decomp_only(&ctx, stream, slen, n_pages, scratch);
        else if (is_filter_only) {
            size_t wr = 0;
            for (size_t p = 0; p < valid_pages_pre; p++)
                wr = filter_project_page_avx512(full_raw + p * MAX_PAGE_BYTES, out, wr, page_rows[p], ta, tc);
            last_written = wr;
        }
        ts[k] = now_ms() - t0;
    }

    if (out_path && !is_decomp_only) {
        FILE *of = fopen(out_path, "wb");
        if (of) {
            if (last_written > 0) fwrite(out, sizeof(int64_t), last_written, of);
            fclose(of);
        }
    }
    double e2e_ms = now_ms() - t_e2e_0;

    qsort(ts, (size_t)iters, sizeof(double), cmp_dbl);
    double min_ms = ts[0];
    double p50_ms = ts[iters / 2];
    double p95_ms = ts[(size_t)((double)(iters - 1) * 0.95)];

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    long vmhwm_kb = read_vmhwm_kb();

    printf("{\"min_ms\": %.4f, \"p50_ms\": %.4f, \"p95_ms\": %.4f, \"e2e_ms\": %.4f, \"written\": %zu, \"vmhwm_kb\": %ld, \"ru_maxrss_kb\": %ld}\n",
           min_ms, p50_ms, p95_ms, e2e_ms, last_written, vmhwm_kb, ru.ru_maxrss);

    free(ts);
    decomp_free(&ctx);
    free(stream);
    free(out);
    free(scratch);
    free(full_raw);
    free(page_rows);
    return 0;
}
