/* Track 6 shared primitives: SplitMix64, wrap, accumulators, partitions, affinity.
 * UNVERIFIED orchestration helpers live here. Tile-kernel semantics match kernels.h. */
#ifndef RATTLE_TRILLION_COMMON_H
#define RATTLE_TRILLION_COMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define GOLDEN 0x9E3779B97F4A7C15ULL
#define SPLITMIX_C1 0xBF58476D1CE4E5B9ULL
#define SPLITMIX_C2 0x94D049BB133111EBULL
#define PRED_A 100
#define PRED_C 500
#define INT64_MIN_C ((int64_t)(1ULL << 63))
#define INT64_MAX_C ((int64_t)((1ULL << 63) - 1ULL))

typedef struct {
    uint64_t count;
    __int128 sum;
    int64_t min_v;
    int64_t max_v;
    uint64_t digest;
    uint64_t idx_xor;
    uint64_t rows_seen;
} Acc;

static inline uint64_t splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * SPLITMIX_C1;
    z = (z ^ (z >> 27)) * SPLITMIX_C2;
    return z ^ (z >> 31);
}

static inline uint64_t lane_u64(uint64_t row, unsigned lane) {
    return splitmix64_mix(row * 4ULL + (uint64_t)lane + GOLDEN);
}

static inline int64_t wrap_proj(int64_t ai, int64_t bi) {
    return (int64_t)((uint64_t)ai * 3ULL + (uint64_t)bi);
}

static inline int32_t to_i32(uint64_t u) { return (int32_t)(uint32_t)u; }

static inline int row_matches_ab(int64_t a, int64_t c, int b_valid) {
    return (a > PRED_A) & (c < PRED_C) & b_valid;
}

static inline int row_matches_c(int64_t a, int b_valid, uint32_t sel) {
    return (((uint64_t)a % 10000ULL) < (uint64_t)sel) & b_valid;
}

static inline int64_t row_proj_c(int64_t a, int64_t b, int32_t c32) {
    if (a > 0) return wrap_proj(a, b);
    return (int64_t)((uint64_t)a - (uint64_t)(int64_t)c32);
}

static inline uint64_t row_digest(uint64_t idx, int64_t val, unsigned is_null) {
    uint64_t mixed = idx ^ (uint64_t)val ^ ((uint64_t)(is_null & 0xFFu) << 56);
    return splitmix64_mix(mixed + GOLDEN);
}

static inline Acc acc_identity(void) {
    Acc a;
    a.count = 0;
    a.sum = 0;
    a.min_v = INT64_MAX_C;
    a.max_v = INT64_MIN_C;
    a.digest = 0;
    a.idx_xor = 0;
    a.rows_seen = 0;
    return a;
}

static inline uint64_t xor_to(uint64_t n) {
    /* 0^1^...^n */
    switch (n & 3ULL) {
    case 0: return n;
    case 1: return 1;
    case 2: return n + 1;
    default: return 0;
    }
}

static inline uint64_t xor_interval(uint64_t start, uint64_t end) {
    /* XOR of every integer in [start, end). Identity, not an approximation. */
    if (end == 0 || start >= end) return 0;
    uint64_t hi = xor_to(end - 1);
    if (start == 0) return hi;
    return hi ^ xor_to(start - 1);
}

static inline void acc_see(Acc *a, uint64_t idx) {
    a->rows_seen += 1;
    a->idx_xor ^= idx;
}

static inline void acc_see_range(Acc *a, uint64_t start, uint64_t end) {
    a->rows_seen += (end - start);
    a->idx_xor ^= xor_interval(start, end);
}

static inline void acc_surviving(Acc *a, uint64_t idx, int64_t proj) {
    a->count += 1;
    a->sum += proj;
    if (proj < a->min_v) a->min_v = proj;
    if (proj > a->max_v) a->max_v = proj;
    a->digest ^= row_digest(idx, proj, 0);
}

static inline Acc acc_merge(Acc x, Acc y) {
    Acc z;
    z.count = x.count + y.count;
    z.sum = x.sum + y.sum;
    z.min_v = x.min_v < y.min_v ? x.min_v : y.min_v;
    z.max_v = x.max_v > y.max_v ? x.max_v : y.max_v;
    z.digest = x.digest ^ y.digest;
    z.idx_xor = x.idx_xor ^ y.idx_xor;
    z.rows_seen = x.rows_seen + y.rows_seen;
    return z;
}

static inline void *xaligned(size_t n) {
    void *p = NULL;
    size_t sz = n ? n : 64;
    if (posix_memalign(&p, 64, sz) != 0) {
        fprintf(stderr, "posix_memalign(%zu) failed\n", sz);
        abort();
    }
    memset(p, 0, sz);
    return p;
}

static inline int set_affinity(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static inline int n_online_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}

static inline uint64_t rss_hwm_bytes(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "VmHWM: %" SCNu64, &kb) == 1) break;
    }
    fclose(f);
    return kb * 1024ULL;
}

typedef struct {
    uint64_t start;
    uint64_t end;
} Range;

static inline void split_range(uint64_t n, int nthreads, Range *out) {
    uint64_t base = n / (uint64_t)nthreads;
    uint64_t rem = n % (uint64_t)nthreads;
    uint64_t s = 0;
    for (int t = 0; t < nthreads; t++) {
        uint64_t extra = (uint64_t)t < rem ? 1 : 0;
        out[t].start = s;
        out[t].end = s + base + extra;
        s = out[t].end;
    }
}

#endif
