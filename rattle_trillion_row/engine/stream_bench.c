/* Multithreaded STREAM Copy + Triad. Reports GB/s for 1..N threads. */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    double *a, *b, *c;
    size_t start, end;
    double scalar;
    int op; /* 0 copy, 1 triad */
    int cpu;
    int affinity;
} Job;

static uint64_t nsec_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void *run_job(void *arg) {
    Job *j = (Job *)arg;
    if (j->affinity) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(j->cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    if (j->op == 0) {
        for (size_t i = j->start; i < j->end; i++) j->c[i] = j->a[i];
    } else {
        for (size_t i = j->start; i < j->end; i++) j->a[i] = j->b[i] + j->scalar * j->c[i];
    }
    return NULL;
}

static double run_op(double *a, double *b, double *c, size_t n, int nthreads, int op, int affinity) {
    int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus < 1) ncpus = 1;
    pthread_t *ths = malloc((size_t)nthreads * sizeof(pthread_t));
    Job *jobs = malloc((size_t)nthreads * sizeof(Job));
    size_t base = n / (size_t)nthreads, rem = n % (size_t)nthreads, s = 0;
    uint64_t t0 = nsec_now();
    for (int t = 0; t < nthreads; t++) {
        size_t extra = (size_t)t < rem ? 1 : 0;
        jobs[t].a = a; jobs[t].b = b; jobs[t].c = c;
        jobs[t].start = s;
        jobs[t].end = s + base + extra;
        jobs[t].scalar = 3.0;
        jobs[t].op = op;
        jobs[t].cpu = t % ncpus;
        jobs[t].affinity = affinity;
        s = jobs[t].end;
        if (nthreads == 1) run_job(&jobs[t]);
        else pthread_create(&ths[t], NULL, run_job, &jobs[t]);
    }
    if (nthreads > 1) for (int t = 0; t < nthreads; t++) pthread_join(ths[t], NULL);
    uint64_t dt = nsec_now() - t0;
    free(ths); free(jobs);
    /* Copy: 2 arrays, Triad: 3 arrays */
    double bytes = (op == 0 ? 2.0 : 3.0) * (double)n * 8.0;
    return bytes / ((double)dt * 1e-9) / 1e9;
}

int main(int argc, char **argv) {
    size_t n = 20 * 1000 * 1000; /* 20e6 doubles * 3 ≈ 480 MiB */
    int max_t = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int iters = 5;
    if (argc > 1) n = strtoull(argv[1], NULL, 10);
    if (argc > 2) max_t = atoi(argv[2]);
    if (max_t < 1) max_t = 1;
    double *a, *b, *c;
    if (posix_memalign((void **)&a, 64, n * 8) || posix_memalign((void **)&b, 64, n * 8) ||
        posix_memalign((void **)&c, 64, n * 8)) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    for (size_t i = 0; i < n; i++) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 3.0;
    }
    printf("{\n  \"n_doubles\": %zu,\n  \"bytes_per_array\": %zu,\n  \"threads\": [\n", n, n * 8);
    for (int t = 1; t <= max_t; t++) {
        double best_copy = 0, best_triad = 0;
        for (int it = 0; it < iters; it++) {
            double g1 = run_op(a, b, c, n, t, 0, 1);
            double g2 = run_op(a, b, c, n, t, 1, 1);
            if (g1 > best_copy) best_copy = g1;
            if (g2 > best_triad) best_triad = g2;
        }
        printf("    {\"threads\": %d, \"copy_gbs_best\": %.4f, \"triad_gbs_best\": %.4f}%s\n",
               t, best_copy, best_triad, t == max_t ? "" : ",");
    }
    printf("  ]\n}\n");
    free(a); free(b); free(c);
    return 0;
}
