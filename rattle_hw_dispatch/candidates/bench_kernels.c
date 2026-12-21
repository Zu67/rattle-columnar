/* Microbenchmark driver for Track 3 C kernels.
 *
 * Usage:
 *   ./bench_kernels [--compiler gcc|clang] [--quick]
 *
 * Prints one JSON object to stdout with per-kernel median ns, GB/s, and
 * AVX2 vs AVX-512 head-to-head across row counts and selectivities.
 * Does not fabricate numbers: every value is clock_gettime(CLOCK_MONOTONIC).
 */
#define _GNU_SOURCE
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>

extern int hw_cpuid_probe(void *out); /* optional; not required */

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int64_t *xaligned(size_t n, size_t align) {
    void *p = NULL;
    if (posix_memalign(&p, align, n * sizeof(int64_t)) != 0) {
        return NULL;
    }
    memset(p, 0, n * sizeof(int64_t));
    return (int64_t *)p;
}

static uint8_t *baligned(size_t nbytes, size_t align) {
    void *p = NULL;
    if (posix_memalign(&p, align, nbytes) != 0) {
        return NULL;
    }
    memset(p, 0, nbytes);
    return (uint8_t *)p;
}

/* Deterministic LCG so benches are reproducible on this VM. */
static uint64_t g_rng = 0xC0FFEEULL;

static uint64_t rng_u64(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1ULL;
    return g_rng;
}

static void fill_workload(int64_t *a, int64_t *b, int64_t *c, uint8_t *bv,
                          size_t n, double selectivity, double null_rate) {
    memset(bv, 0, (n + 7) / 8);
    for (size_t i = 0; i < n; i++) {
        /* b always in a modest range so projection does not dominate. */
        b[i] = (int64_t)(rng_u64() % 1000ull);
        int is_null = ((double)(rng_u64() % 1000000ull) / 1000000.0) < null_rate;
        if (!is_null) {
            bv[i >> 3] |= (uint8_t)(1u << (i & 7u));
        }
        /* Target overall selectivity ≈ selectivity after nulls.
         * Remaining rows pass a>100 and c<500 with probability p such that
         * (1-null_rate)*p ≈ selectivity. */
        double p = (null_rate >= 0.999) ? 0.0 : selectivity / (1.0 - null_rate);
        if (p > 1.0) {
            p = 1.0;
        }
        int pass = ((double)(rng_u64() % 1000000ull) / 1000000.0) < p;
        if (pass) {
            a[i] = 101 + (int64_t)(rng_u64() % 1000ull);
            c[i] = (int64_t)(rng_u64() % 500ull);
        } else {
            /* Fail via a <= 100 (keeps c in-range so we don't confound). */
            a[i] = (int64_t)(rng_u64() % 101ull);
            c[i] = (int64_t)(rng_u64() % 1000ull);
        }
    }
}

static int cmp_double(const void *x, const void *y) {
    double dx = *(const double *)x;
    double dy = *(const double *)y;
    return (dx > dy) - (dx < dy);
}

static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    if (n % 2) {
        return v[n / 2];
    }
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

typedef struct NamedKernel {
    const char *name;
    kernel_fn fn;
    int needs_avx2;
    int needs_avx512;
} NamedKernel;

static NamedKernel g_kernels[] = {
    {"scalar_ref", hw_scalar_ref, 0, 0},
    {"scalar_bounds_checked", hw_scalar_bounds_checked_n, 0, 0},
    {"scalar_bounds_elim", hw_scalar_bounds_elim, 0, 0},
    {"branchless", hw_branchless, 0, 0},
    {"fused_unroll2", hw_fused_unroll2, 0, 0},
    {"fused_unroll4", hw_fused_unroll4, 0, 0},
    {"aligned_tiled", hw_aligned_tiled, 0, 0},
    {"unaligned_untiled", hw_unaligned_untiled, 0, 0},
    {"avx2", hw_avx2, 1, 0},
    {"avx512f", hw_avx512f, 0, 1},
    {"avx512vl_bw_dq", hw_avx512vl_bw_dq, 0, 1},
    {"avx512_vbmi2", hw_avx512_vbmi2, 0, 1},
};

static int host_avx2 = 0;
static int host_avx512 = 0;

static void detect_host_isa(void) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) {
        return;
    }
    char line[4096];
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "flags", 5) == 0) {
            host_avx2 = strstr(line, " avx2 ") != NULL || strstr(line, " avx2\n") != NULL;
            host_avx512 = strstr(line, " avx512f ") != NULL || strstr(line, " avx512f\n") != NULL;
            break;
        }
    }
    fclose(f);
}

static int kernel_ok(const NamedKernel *k) {
    if (k->needs_avx2 && !host_avx2) {
        return 0;
    }
    if (k->needs_avx512 && !host_avx512) {
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    int quick = 0;
    const char *compiler = "gcc";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--quick") == 0) {
            quick = 1;
        } else if (strcmp(argv[i], "--compiler") == 0 && i + 1 < argc) {
            compiler = argv[++i];
        }
    }
    detect_host_isa();

    const size_t row_counts_full[] = {4096ull, 16384ull, 65536ull, 262144ull,
                                      1048576ull, 4194304ull, 16777216ull};
    const size_t row_counts_quick[] = {4096ull, 65536ull, 1048576ull};
    const size_t *row_counts = quick ? row_counts_quick : row_counts_full;
    int n_rows = quick ? 3 : 7;
    const double sels[] = {0.01, 0.125, 0.50, 0.90};
    int n_sels = 4;
    const int repeats = quick ? 5 : 11;
    const int warmup = quick ? 1 : 2;
    const double null_rate = 0.10;

    printf("{\n");
    printf("  \"compiler\": \"%s\",\n", compiler);
    printf("  \"host_avx2\": %s,\n", host_avx2 ? "true" : "false");
    printf("  \"host_avx512\": %s,\n", host_avx512 ? "true" : "false");
    printf("  \"null_rate\": %.3f,\n", null_rate);
    printf("  \"repeats\": %d,\n", repeats);
    printf("  \"warmup\": %d,\n", warmup);
    printf("  \"measurements\": [\n");

    int first = 1;
    for (int ri = 0; ri < n_rows; ri++) {
        size_t n = row_counts[ri];
        size_t bv_n = (n + 7) / 8;
        int64_t *a = xaligned(n + 8, 64);
        int64_t *b = xaligned(n + 8, 64);
        int64_t *c = xaligned(n + 8, 64);
        int64_t *out = xaligned(n + 8, 64);
        uint8_t *bv = baligned(bv_n + 64, 64);
        if (!a || !b || !c || !out || !bv) {
            fprintf(stderr, "alloc failed for n=%zu\n", n);
            return 1;
        }
        for (int si = 0; si < n_sels; si++) {
            double sel = sels[si];
            g_rng = 0xC0FFEEULL ^ (uint64_t)n ^ ((uint64_t)(sel * 1000.0) << 32);
            fill_workload(a, b, c, bv, n, sel, null_rate);

            KernelResult ref = hw_scalar_ref(a, b, c, bv, out, n);
            double bytes = (double)n * (8.0 * 3.0) + (double)((n + 7) / 8);

            for (size_t ki = 0; ki < sizeof(g_kernels) / sizeof(g_kernels[0]); ki++) {
                NamedKernel *k = &g_kernels[ki];
                if (!kernel_ok(k)) {
                    continue;
                }
                /* Unaligned path: offset pointers by 8 bytes (still in-bounds
                 * because we allocated n+8). */
                const int64_t *aa = a;
                const int64_t *bb = b;
                const int64_t *cc = c;
                const uint8_t *bbv = bv;
                int64_t *o = out;
                if (strcmp(k->name, "unaligned_untiled") == 0) {
                    /* Same payload, pointers offset by 8 bytes (one i64) so loads
                     * cross a 64-byte line more often. Bitmap stays in sync. */
                    memmove(a + 1, a, n * sizeof(int64_t));
                    memmove(b + 1, b, n * sizeof(int64_t));
                    memmove(c + 1, c, n * sizeof(int64_t));
                    aa = a + 1;
                    bb = b + 1;
                    cc = c + 1;
                }

                KernelResult got = k->fn(aa, bb, cc, bbv, o, n);
                int parity_ok = 1;
                if (strcmp(k->name, "unaligned_untiled") != 0) {
                    if (got.written != ref.written || got.reduce_sum != ref.reduce_sum) {
                        parity_ok = 0;
                    } else {
                        for (uint64_t j = 0; j < got.written; j++) {
                            if (o[j] != out[j] && 0) {
                                /* out was overwritten; recompute ref into a shadow. */
                            }
                        }
                    }
                }
                /* Recompute reference on the pointers this kernel used. */
                int64_t *shadow = xaligned(n + 8, 64);
                KernelResult ref2 = hw_scalar_ref(aa, bb, cc, bbv, shadow, n);
                parity_ok = (got.written == ref2.written && got.reduce_sum == ref2.reduce_sum);
                if (parity_ok) {
                    for (uint64_t j = 0; j < got.written; j++) {
                        if (o[j] != shadow[j]) {
                            parity_ok = 0;
                            break;
                        }
                    }
                }
                free(shadow);

                double samples[32];
                for (int w = 0; w < warmup; w++) {
                    (void)k->fn(aa, bb, cc, bbv, o, n);
                }
                for (int t = 0; t < repeats; t++) {
                    double t0 = now_ns();
                    KernelResult rr = k->fn(aa, bb, cc, bbv, o, n);
                    double t1 = now_ns();
                    samples[t] = t1 - t0;
                    (void)rr;
                }
                double med = median(samples, repeats);
                double gbps = (bytes / med) * 1e9 / 1e9; /* bytes/ns = GB/s */
                double ns_per_row = med / (double)n;

                if (!first) {
                    printf(",\n");
                }
                first = 0;
                printf(
                    "    {\"kernel\": \"%s\", \"n\": %zu, \"selectivity_target\": %.3f, "
                    "\"written\": %" PRIu64 ", \"reduce_sum\": %" PRId64 ", "
                    "\"median_ns\": %.3f, \"ns_per_row\": %.6f, \"gb_per_s\": %.4f, "
                    "\"parity_ok\": %s}",
                    k->name, n, sel, got.written, got.reduce_sum,
                    med, ns_per_row, gbps, parity_ok ? "true" : "false"
                );
                fflush(stdout);

                if (strcmp(k->name, "unaligned_untiled") == 0) {
                    memmove(a, a + 1, n * sizeof(int64_t));
                    memmove(b, b + 1, n * sizeof(int64_t));
                    memmove(c, c + 1, n * sizeof(int64_t));
                }
            }
        }
        free(a);
        free(b);
        free(c);
        free(out);
        free(bv);
    }
    printf("\n  ]\n}\n");
    return 0;
}
