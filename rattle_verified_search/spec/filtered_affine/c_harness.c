/* Locked dry-run-ci contract harness for filtered_affine_v1.
 * SIMULATED_CI_ONLY when compiled without a rattle verdict binary.
 *
 * stdin  : u32 n | i64 a[n] | i64 b[n] | i64 c[n] | u8 b_valid[ceil(n/8)]
 * once   : stdout binary  u32 count | i64 out[count] | u8 out_valid[count]
 * bench  : stdout JSON timings only (label SIMULATED_CI_ONLY)
 *
 * Kernel must provide:
 *   size_t kernel_run(const int64_t *a, const int64_t *b, const int64_t *c,
 *                     const uint8_t *b_valid, int64_t *out, uint8_t *out_valid,
 *                     size_t n);
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef SIMULATED_CI_ONLY
#define SIMULATED_CI_ONLY 1
#endif

size_t kernel_run(const int64_t *a, const int64_t *b, const int64_t *c,
                  const uint8_t *b_valid, int64_t *out, uint8_t *out_valid,
                  size_t n);

static uint64_t nsec_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int read_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0;
    while (off < n) {
        ssize_t r = read(fd, p + off, n - off);
        if (r <= 0) return -1;
        off += (size_t)r;
    }
    return 0;
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < n) {
        ssize_t r = write(fd, p + off, n - off);
        if (r <= 0) return -1;
        off += (size_t)r;
    }
    return 0;
}

static long read_vmhwm_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "VmHWM: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb;
}

int main(int argc, char **argv) {
    const char *mode = "once";
    int warmup = 1;
    int trials = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "bench")) mode = "bench";
        else if (!strcmp(argv[i], "pipe")) mode = "pipe";
        else if (!strncmp(argv[i], "--warmup=", 9)) warmup = atoi(argv[i] + 9);
        else if (!strncmp(argv[i], "--trials=", 9)) trials = atoi(argv[i] + 9);
    }

    /* F-101: same in-process op=1 / op=2 protocol as live rattle verdict binaries. */
    if (!strcmp(mode, "pipe")) {
        uint8_t op = 0;
        uint32_t n32 = 0;
        size_t n = 0, nbytes = 0;
        int64_t *a = NULL, *b = NULL, *c = NULL, *out = NULL;
        uint8_t *bv = NULL, *ov = NULL;
        for (;;) {
            if (read_all(0, &op, 1) != 0) return 0;
            if (op == 1u) {
                if (read_all(0, &n32, 4) != 0) return 2;
                n = (size_t)n32;
                nbytes = (n + 7) / 8;
                free(a); free(b); free(c); free(bv); free(out); free(ov);
                a = (int64_t *)malloc(n ? n * 8 : 8);
                b = (int64_t *)malloc(n ? n * 8 : 8);
                c = (int64_t *)malloc(n ? n * 8 : 8);
                bv = (uint8_t *)malloc(nbytes ? nbytes : 1);
                out = (int64_t *)malloc(n ? n * 8 : 8);
                ov = (uint8_t *)malloc(n ? n : 1);
                if (!a || !b || !c || !bv || !out || !ov) return 3;
                if (n && read_all(0, a, n * 8) != 0) return 4;
                if (n && read_all(0, b, n * 8) != 0) return 4;
                if (n && read_all(0, c, n * 8) != 0) return 4;
                if (nbytes && read_all(0, bv, nbytes) != 0) return 4;
                size_t cnt = kernel_run(a, b, c, bv, out, ov, n);
                uint32_t c32 = (uint32_t)cnt;
                if (write_all(1, &c32, 4) != 0) return 5;
                if (cnt && write_all(1, out, cnt * 8) != 0) return 5;
                if (cnt && write_all(1, ov, cnt) != 0) return 5;
            } else if (op == 2u) {
                uint64_t iters = 0;
                if (read_all(0, &iters, 8) != 0) return 2;
                uint64_t last = 0;
                for (uint64_t k = 0; k < iters; k++) {
                    last = (uint64_t)kernel_run(a, b, c, bv, out, ov, n);
                }
                if (write_all(1, &last, 8) != 0) return 5;
            } else {
                return 6;
            }
        }
    }

    uint32_t n32 = 0;
    if (read_all(0, &n32, 4) != 0) return 2;
    size_t n = (size_t)n32;
    int64_t *a = (int64_t *)malloc(n * 8);
    int64_t *b = (int64_t *)malloc(n * 8);
    int64_t *c = (int64_t *)malloc(n * 8);
    size_t nbytes = (n + 7) / 8;
    uint8_t *bv = (uint8_t *)malloc(nbytes ? nbytes : 1);
    int64_t *out = (int64_t *)malloc(n * 8);
    uint8_t *ov = (uint8_t *)malloc(n ? n : 1);
    if (!a || !b || !c || !bv || !out || !ov) return 3;
    if (read_all(0, a, n * 8) != 0) return 4;
    if (read_all(0, b, n * 8) != 0) return 4;
    if (read_all(0, c, n * 8) != 0) return 4;
    if (read_all(0, bv, nbytes) != 0) return 4;

    if (!strcmp(mode, "bench")) {
        for (int w = 0; w < warmup; w++) {
            (void)kernel_run(a, b, c, bv, out, ov, n);
        }
        printf("{\"label\":\"SIMULATED_CI_ONLY\",\"trials_ns\":[");
        for (int t = 0; t < trials; t++) {
            uint64_t t0 = nsec_now();
            (void)kernel_run(a, b, c, bv, out, ov, n);
            uint64_t dt = nsec_now() - t0;
            printf("%s%llu", t ? "," : "", (unsigned long long)dt);
        }
        size_t cnt = kernel_run(a, b, c, bv, out, ov, n);
        long rss = read_vmhwm_kb();
        printf("],\"count\":%zu,\"vmhwm_kb\":%ld}\n", cnt, rss);
        return 0;
    }

    size_t cnt = kernel_run(a, b, c, bv, out, ov, n);
    uint32_t c32 = (uint32_t)cnt;
    if (write_all(1, &c32, 4) != 0) return 5;
    if (cnt && write_all(1, out, cnt * 8) != 0) return 5;
    if (cnt && write_all(1, ov, cnt) != 0) return 5;
    return 0;
}
