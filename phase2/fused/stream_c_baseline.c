#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>
#include <libdeflate.h>

#define PAGE_ROWS 2048
#define COL_BYTES (PAGE_ROWS * 8)
#define BM_BYTES  (PAGE_ROWS / 8)
#define PAGE_BYTES (COL_BYTES * 3 + BM_BYTES) /* 49,408 bytes */

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

/* Read standalone process peak RSS (VmHWM in KiB) from /proc/self/status.
 * Unlike getrusage(RUSAGE_SELF).ru_maxrss, VmHWM does NOT inherit the parent
 * process's peak RSS across fork+exec, giving a like-for-like measurement
 * matching the Rattle worker's /proc/<pid>/status VmHWM. */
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

static size_t filter_project_page(const uint8_t *page, int64_t *out) {
    const int64_t *a = (const int64_t *)(page);
    const int64_t *b = (const int64_t *)(page + COL_BYTES);
    const int64_t *c = (const int64_t *)(page + COL_BYTES * 2);
    const uint8_t *bv = page + COL_BYTES * 3;
    size_t written = 0;
    for (size_t i = 0; i < PAGE_ROWS; i++) {
        int64_t ai = a[i];
        int64_t ci = c[i];
        if (ai > 100 && ci < 500 && ((bv[i >> 3] >> (i & 7)) & 1)) {
            out[written++] = (int64_t)((uint64_t)ai * 3ULL + (uint64_t)b[i]);
        }
    }
    return written;
}

/* usage: stream_c_baseline <zlib|libdeflate> <stream_file> <n_pages> <warmup> <iters> <out_file_or_dash> */
int main(int argc, char **argv) {
    if (argc < 7) return 2;
    const char *mode = argv[1];
    const char *in_path = argv[2];
    size_t n_pages = (size_t)strtoull(argv[3], NULL, 10);
    int warmup = atoi(argv[4]);
    int iters = atoi(argv[5]);
    const char *out_path = argv[6];
    int use_ld = (strcmp(mode, "libdeflate") == 0);

    FILE *f = fopen(in_path, "rb");
    if (!f) return 3;
    fseek(f, 0, SEEK_END);
    size_t comp_len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *stream = malloc(comp_len);
    if (!stream || fread(stream, 1, comp_len, f) != comp_len) return 4;
    fclose(f);

    uint8_t scratch[PAGE_BYTES]; /* 49.4 KB fixed page scratch buffer */
    int64_t *out_buf = malloc(n_pages * PAGE_ROWS * sizeof(int64_t));
    if (!out_buf) return 5;

    struct libdeflate_decompressor *ld = use_ld ? libdeflate_alloc_decompressor() : NULL;
    size_t last_written = 0;

    printf("{\"mode\":\"%s\",\"n_pages\":%zu,\"runs\":[", mode, n_pages);
    for (int r = 0; r < warmup + iters; r++) {
        size_t pos = 0;
        size_t total_written = 0;
        double decomp_us = 0.0, compute_us = 0.0;
        double t_all0 = now_us();
        for (size_t p = 0; p < n_pages; p++) {
            uint32_t clen = 0;
            memcpy(&clen, stream + pos, 4);
            pos += 4;
            double td0 = now_us();
            if (use_ld) {
                size_t actual = 0;
                if (libdeflate_zlib_decompress(ld, stream + pos, clen, scratch, PAGE_BYTES, &actual) != LIBDEFLATE_SUCCESS || actual != PAGE_BYTES) {
                    return 6;
                }
            } else {
                uLongf dlen = PAGE_BYTES;
                if (uncompress(scratch, &dlen, stream + pos, clen) != Z_OK || dlen != PAGE_BYTES) {
                    return 7;
                }
            }
            double td1 = now_us();
            decomp_us += (td1 - td0);
            pos += clen;

            double tc0 = now_us();
            total_written += filter_project_page(scratch, out_buf + total_written);
            double tc1 = now_us();
            compute_us += (tc1 - tc0);
        }
        double t_all1 = now_us();
        last_written = total_written;
        if (r >= warmup) {
            if (r > warmup) printf(",");
            printf("{\"total_us\":%.2f,\"decomp_us\":%.2f,\"filter_us\":%.2f,\"written\":%zu}",
                   t_all1 - t_all0, decomp_us, compute_us, total_written);
        }
    }
    long vmhwm_kb = read_self_vmhwm_kb();
    printf("],\"written\":%zu,\"peak_rss_kb\":%ld,\"peak_rss_metric\":\"VmHWM\"}\n", last_written, vmhwm_kb);

    if (strcmp(out_path, "-") != 0) {
        FILE *of = fopen(out_path, "wb");
        if (!of) return 8;
        fwrite(out_buf, sizeof(int64_t), last_written, of);
        fclose(of);
    }
    if (ld) libdeflate_free_decompressor(ld);
    free(out_buf);
    free(stream);
    return 0;
}
