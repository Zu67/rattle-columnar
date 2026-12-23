#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>
#include <libdeflate.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static unsigned char* read_all_stdin(size_t *out_len) {
    size_t cap = 1 << 20, len = 0;
    unsigned char *buf = malloc(cap);
    if (!buf) return NULL;
    for (;;) {
        if (len == cap) {
            cap *= 2;
            unsigned char *nb = realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        ssize_t n = read(STDIN_FILENO, buf + len, cap - len);
        if (n < 0) { free(buf); return NULL; }
        if (n == 0) break;
        len += (size_t)n;
    }
    *out_len = len;
    return buf;
}

static int write_all_stdout(const unsigned char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(STDOUT_FILENO, buf + off, len - off);
        if (n <= 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

/* usage: c_deflate_cli <ld|zd> <expected_out_bytes> */
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *mode = argv[1];
    size_t cap = (size_t)strtoull(argv[2], NULL, 10) + 1024;

    double t_start = now_s();
    size_t in_len = 0;
    unsigned char *in = read_all_stdin(&in_len);
    if (!in) return 3;
    double t_read = now_s();

    unsigned char *out = malloc(cap);
    if (!out) { free(in); return 4; }

    size_t out_len = 0;
    double t_c0 = now_s();
    if (strcmp(mode, "ld") == 0) {
        struct libdeflate_decompressor *d = libdeflate_alloc_decompressor();
        enum libdeflate_result r = libdeflate_zlib_decompress(d, in, in_len, out, cap, &out_len);
        libdeflate_free_decompressor(d);
        if (r != LIBDEFLATE_SUCCESS) { free(in); free(out); return 5; }
    } else if (strcmp(mode, "zd") == 0) {
        uLongf ol = (uLongf)cap;
        int rc = uncompress(out, &ol, in, (uLong)in_len);
        if (rc != Z_OK) { free(in); free(out); return 6; }
        out_len = (size_t)ol;
    } else {
        free(in); free(out); return 7;
    }
    double t_c1 = now_s();

    if (write_all_stdout(out, out_len) != 0) { free(in); free(out); return 8; }
    double t_end = now_s();

    fprintf(stderr, "read_ms=%.3f compute_ms=%.3f write_ms=%.3f total_ms=%.3f out=%zu\n",
            (t_read - t_start) * 1e3, (t_c1 - t_c0) * 1e3, (t_end - t_c1) * 1e3,
            (t_end - t_start) * 1e3, out_len);
    free(in);
    free(out);
    return 0;
}
