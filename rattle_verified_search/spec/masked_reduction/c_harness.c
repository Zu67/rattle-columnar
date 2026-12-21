/* Locked dry-run-ci contract harness for masked_reduction_v1.
 * SIMULATED_CI_ONLY when compiled without a rattle verdict binary.
 *
 * stdin : u32 n | i64 a[n] | i64 b[n] | u8 a_valid[ceil(n/8)] | u8 b_valid[ceil(n/8)] | u8 flags[n]
 * once  : stdout binary i64 acc | u8 ovf
 * bench : stdout JSON timings only (label SIMULATED_CI_ONLY)
 *
 * Kernel must provide:
 *   int kernel_run(const int64_t *a, const int64_t *b,
 *                  const uint8_t *a_valid, const uint8_t *b_valid,
 *                  const uint8_t *flags, size_t n, int64_t *acc_out);
 *   returns overflow 0/1.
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

int kernel_run(const int64_t *a, const int64_t *b,
               const uint8_t *a_valid, const uint8_t *b_valid,
               const uint8_t *flags, size_t n, int64_t *acc_out);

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
        int64_t *a = NULL, *b = NULL;
        uint8_t *av = NULL, *bv = NULL, *flags = NULL;
        for (;;) {
            if (read_all(0, &op, 1) != 0) return 0;
            if (op == 1u) {
                if (read_all(0, &n32, 4) != 0) return 2;
                n = (size_t)n32;
                nbytes = (n + 7) / 8;
                free(a); free(b); free(av); free(bv); free(flags);
                a = (int64_t *)malloc(n ? n * 8 : 8);
                b = (int64_t *)malloc(n ? n * 8 : 8);
                av = (uint8_t *)malloc(nbytes ? nbytes : 1);
                bv = (uint8_t *)malloc(nbytes ? nbytes : 1);
                flags = (uint8_t *)malloc(n ? n : 1);
                if (!a || !b || !av || !bv || !flags) return 3;
                if (n && read_all(0, a, n * 8) != 0) return 4;
                if (n && read_all(0, b, n * 8) != 0) return 4;
                if (nbytes && read_all(0, av, nbytes) != 0) return 4;
                if (nbytes && read_all(0, bv, nbytes) != 0) return 4;
                if (n && read_all(0, flags, n) != 0) return 4;
                int64_t acc = 0;
                int ovf = kernel_run(a, b, av, bv, flags, n, &acc);
                uint8_t ov8 = ovf ? 1 : 0;
                if (write_all(1, &acc, 8) != 0) return 5;
                if (write_all(1, &ov8, 1) != 0) return 5;
            } else if (op == 2u) {
                uint64_t iters = 0;
                if (read_all(0, &iters, 8) != 0) return 2;
                int64_t acc = 0;
                int ovf = 0;
                for (uint64_t k = 0; k < iters; k++) {
                    ovf = kernel_run(a, b, av, bv, flags, n, &acc);
                }
                uint64_t last = (uint64_t)ovf;
                if (write_all(1, &last, 8) != 0) return 5;
            } else {
                return 6;
            }
        }
    }

    uint32_t n32 = 0;
    if (read_all(0, &n32, 4) != 0) return 2;
    size_t n = (size_t)n32;
    size_t nbytes = (n + 7) / 8;
    int64_t *a = (int64_t *)malloc(n * 8);
    int64_t *b = (int64_t *)malloc(n * 8);
    uint8_t *av = (uint8_t *)malloc(nbytes ? nbytes : 1);
    uint8_t *bv = (uint8_t *)malloc(nbytes ? nbytes : 1);
    uint8_t *flags = (uint8_t *)malloc(n ? n : 1);
    if (!a || !b || !av || !bv || !flags) return 3;
    if (read_all(0, a, n * 8) != 0) return 4;
    if (read_all(0, b, n * 8) != 0) return 4;
    if (read_all(0, av, nbytes) != 0) return 4;
    if (read_all(0, bv, nbytes) != 0) return 4;
    if (read_all(0, flags, n) != 0) return 4;

    if (!strcmp(mode, "bench")) {
        int64_t acc = 0;
        for (int w = 0; w < warmup; w++) {
            (void)kernel_run(a, b, av, bv, flags, n, &acc);
        }
        printf("{\"label\":\"SIMULATED_CI_ONLY\",\"trials_ns\":[");
        for (int t = 0; t < trials; t++) {
            uint64_t t0 = nsec_now();
            (void)kernel_run(a, b, av, bv, flags, n, &acc);
            uint64_t dt = nsec_now() - t0;
            printf("%s%llu", t ? "," : "", (unsigned long long)dt);
        }
        int ovf = kernel_run(a, b, av, bv, flags, n, &acc);
        long rss = read_vmhwm_kb();
        printf("],\"acc\":%lld,\"ovf\":%d,\"vmhwm_kb\":%ld}\n",
               (long long)acc, ovf, rss);
        return 0;
    }

    int64_t acc = 0;
    int ovf = kernel_run(a, b, av, bv, flags, n, &acc);
    uint8_t ov8 = ovf ? 1 : 0;
    if (write_all(1, &acc, 8) != 0) return 5;
    if (write_all(1, &ov8, 1) != 0) return 5;
    return 0;
}
