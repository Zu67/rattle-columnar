#define _GNU_SOURCE
#include "kernels.h"
#include "inflate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

static long vmhwm_kb(void) {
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

static long ru_maxrss_kb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return ru.ru_maxrss;
}

static double now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static void write_u64(FILE *f, uint64_t v) {
    unsigned char b[8];
    for (int i = 0; i < 8; i++) b[i] = (unsigned char)((v >> (8 * i)) & 0xff);
    fwrite(b, 1, 8, f);
}

static int write_result(const char *path, uint64_t count, uint64_t extra, const void *payload, size_t nbytes) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    write_u64(f, count);
    write_u64(f, extra);
    if (nbytes && fwrite(payload, 1, nbytes, f) != nbytes) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static void usage(void) {
    fprintf(stderr,
        "usage: bench_c --workload W1_numerical|W2_filter|W3_cond_arith|W4_reduction|W5_bitmanip|W6_compressed\n"
        "               --dataset PATH --output PATH [--warmup N] [--trials N] [--inflater auto|zlib|libdeflate|zlib-ng]\n");
}

int main(int argc, char **argv) {
    const char *workload = NULL;
    const char *dataset = NULL;
    const char *output = NULL;
    const char *inflater = "auto";
    int warmup = 3;
    int trials = 15;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--workload") && i + 1 < argc) workload = argv[++i];
        else if (!strcmp(argv[i], "--dataset") && i + 1 < argc) dataset = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) output = argv[++i];
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--trials") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inflater") && i + 1 < argc) inflater = argv[++i];
        else if (!strcmp(argv[i], "--help")) { usage(); return 0; }
        else {
            fprintf(stderr, "unknown arg %s\n", argv[i]);
            usage();
            return 2;
        }
    }
    if (!workload || !dataset || !output) {
        usage();
        return 2;
    }
    if (!kernel_isa_available()) {
        printf("{\"status\":\"SKIPPED\",\"reason\":\"ISA %s not available on this host\",\"isa\":\"%s\","
               "\"timing_scope\":\"kernel_only\"}\n",
               kernel_isa_name(), kernel_isa_name());
        return 0;
    }
    if (!strcmp(inflater, "auto")) inflater = inflate_auto_name();
    if (strcmp(workload, "W6_compressed") == 0 && !inflate_has(inflater)) {
        printf("{\"status\":\"SKIPPED\",\"reason\":\"decompressor %s not available\",\"isa\":\"%s\","
               "\"timing_scope\":\"kernel_only\",\"decompressor\":\"%s\"}\n",
               inflater, kernel_isa_name(), inflater);
        return 0;
    }

    Dataset ds;
    if (dataset_load(dataset, &ds) != 0) {
        fprintf(stderr, "failed to load dataset %s\n", dataset);
        return 3;
    }
    KernelIn in = {
        .a = ds.a, .b = ds.b, .c = ds.c, .valid = ds.valid, .packed = ds.packed,
        .zlib = ds.zlib, .zlib_len = (size_t)ds.h.zlib_len, .n = (size_t)ds.h.n,
        .lo = ds.h.lo, .hi = ds.h.hi, .thresh = ds.h.thresh,
        .n_pages = ds.h.n_pages, .page_rows = ds.h.page_rows,
        .w5_tmp = ds.w5_tmp, .w6_page = ds.w6_page,
    };

    size_t count = 0;
    uint64_t extra = 0;
    size_t payload_bytes = 0;
    const void *payload = NULL;

    double *samples = (double *)malloc((size_t)trials * sizeof(double));
    if (!samples) return 4;

    int total = warmup + trials;
    for (int r = 0; r < total; r++) {
        double t0 = now_ns();
        extra = 0;
        if (!strcmp(workload, "W1_numerical")) {
            count = kernel_w1(&in, ds.out_i64);
            payload = ds.out_i64;
            payload_bytes = count * 8;
        } else if (!strcmp(workload, "W2_filter")) {
            count = kernel_w2(&in, ds.out_i64);
            payload = ds.out_i64;
            payload_bytes = count * 8;
        } else if (!strcmp(workload, "W3_cond_arith")) {
            count = kernel_w3(&in, ds.out_i64);
            payload = ds.out_i64;
            payload_bytes = count * 8;
        } else if (!strcmp(workload, "W4_reduction")) {
            count = kernel_w4(&in, ds.out_i64);
            payload = ds.out_i64;
            payload_bytes = 32;
        } else if (!strcmp(workload, "W5_bitmanip")) {
            count = kernel_w5(&in, ds.out_u32, &extra);
            payload = ds.out_u32;
            payload_bytes = count * 4;
        } else if (!strcmp(workload, "W6_compressed")) {
            count = kernel_w6(&in, ds.out_i64, inflater);
            payload = ds.out_i64;
            payload_bytes = count * 8;
        } else {
            fprintf(stderr, "unknown workload %s\n", workload);
            return 5;
        }
        double t1 = now_ns();
        if (r >= warmup) samples[r - warmup] = t1 - t0;
    }

    if (write_result(output, count, extra, payload, payload_bytes) != 0) {
        fprintf(stderr, "failed to write %s\n", output);
        return 6;
    }

    printf("{\"status\":\"ok\",\"isa\":\"%s\",\"inflater\":\"%s\",\"decompressor\":\"%s\","
           "\"timing_scope\":\"kernel_only\",\"count\":%zu,\"extra\":%llu,"
           "\"vmhwm_kb\":%ld,\"ru_maxrss_kb\":%ld,\"ns\":[",
           kernel_isa_name(), inflater,
           strcmp(workload, "W6_compressed") == 0 ? inflater : "none",
           count, (unsigned long long)extra, vmhwm_kb(), ru_maxrss_kb());
    for (int i = 0; i < trials; i++) {
        if (i) putchar(',');
        printf("%.1f", samples[i]);
    }
    printf("]}\n");
    free(samples);
    dataset_free(&ds);
    return 0;
}
