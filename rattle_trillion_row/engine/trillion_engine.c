/* Track 6 multithreaded driver.
 *
 * VERIFIED KERNELS: per-tile scalar/AVX2/AVX-512 filter+project (see ../kernels .rt files).
 * UNVERIFIED ORCHESTRATION: pthreads, affinity, range partitioning, reduction merge,
 *                           first-touch allocation, generation, this driver.
 *
 * Anti-DCE: every run prints digest/count/sum/min/max and writes a volatile sink.
 */
#include "kernels.h"
#include <getopt.h>
#include <time.h>

static volatile uint64_t g_sink;

static uint64_t nsec_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
    int tid;
    int nthreads;
    int ncpus;
    int affinity;
    int isa;
    int cat;
    uint32_t sel;
    uint64_t start, end;
    size_t tile_n;
    const int64_t *a;
    const int64_t *b;
    const int64_t *c;
    const uint8_t *bv;
    Acc acc;
    uint64_t kernel_ns;
    uint64_t gen_ns;
} Worker;

static void *worker_fn(void *arg) {
    Worker *w = (Worker *)arg;
    if (w->affinity) {
        int cpu = w->tid % (w->ncpus > 0 ? w->ncpus : 1);
        set_affinity(cpu);
    }
    w->acc = acc_identity();
    w->kernel_ns = 0;
    w->gen_ns = 0;
    if (w->cat == CAT_A) {
        uint64_t t0 = nsec_now();
        repeated_ab(w->a, w->b, w->c, w->bv, w->tile_n, w->start, w->end, w->isa, &w->acc);
        w->kernel_ns = nsec_now() - t0;
    } else if (w->cat == CAT_B) {
        stream_ab(w->start, w->end, w->isa, &w->acc, &w->kernel_ns, &w->gen_ns);
    } else {
        stream_c(w->start, w->end, w->sel, w->isa, &w->acc, &w->kernel_ns, &w->gen_ns);
    }
    return NULL;
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s --cat A|B|C --n ROWS [--threads T] [--isa auto|scalar|avx2|avx512]\n"
            "          [--tile N] [--sel 100|1250|5000] [--affinity 0|1] [--compiler LABEL]\n",
            argv0);
}

int main(int argc, char **argv) {
    const char *cat_s = "B";
    uint64_t n = 10000000ULL;
    int nthreads = 1;
    const char *isa_s = "auto";
    size_t tile_n = 65536;
    uint32_t sel = 1250;
    int affinity = 1;
    const char *compiler = "gcc";

    static struct option opts[] = {
        {"cat", required_argument, 0, 'c'},
        {"n", required_argument, 0, 'n'},
        {"threads", required_argument, 0, 't'},
        {"isa", required_argument, 0, 'i'},
        {"tile", required_argument, 0, 'T'},
        {"sel", required_argument, 0, 's'},
        {"affinity", required_argument, 0, 'a'},
        {"compiler", required_argument, 0, 'C'},
        {0, 0, 0, 0},
    };
    int opt;
    while ((opt = getopt_long(argc, argv, "c:n:t:i:T:s:a:C:", opts, NULL)) != -1) {
        switch (opt) {
        case 'c': cat_s = optarg; break;
        case 'n': n = strtoull(optarg, NULL, 10); break;
        case 't': nthreads = atoi(optarg); break;
        case 'i': isa_s = optarg; break;
        case 'T': tile_n = (size_t)strtoull(optarg, NULL, 10); break;
        case 's': sel = (uint32_t)atoi(optarg); break;
        case 'a': affinity = atoi(optarg); break;
        case 'C': compiler = optarg; break;
        default: usage(argv[0]); return 2;
        }
    }
    if (nthreads < 1) nthreads = 1;
    if (tile_n < 8) tile_n = 8;
    tile_n = (tile_n + 7) & ~(size_t)7; /* 8-row aligned */

    int cat = CAT_B;
    if (cat_s[0] == 'A' || cat_s[0] == 'a') cat = CAT_A;
    else if (cat_s[0] == 'C' || cat_s[0] == 'c') cat = CAT_C;
    else cat = CAT_B;

    int isa = ISA_AUTO;
    if (strcmp(isa_s, "scalar") == 0) isa = ISA_SCALAR;
    else if (strcmp(isa_s, "avx2") == 0) isa = ISA_AVX2;
    else if (strcmp(isa_s, "avx512") == 0) isa = ISA_AVX512;
    int isa_eff = isa == ISA_AUTO ? detect_isa() : isa;

    int ncpus = n_online_cpus();
    int oversub = nthreads > ncpus;

    int64_t *tile_a = NULL, *tile_b = NULL, *tile_c = NULL;
    uint8_t *tile_bv = NULL;
    uint64_t unique_rows = n;
    uint64_t unique_bytes = n * 24ULL + (n + 7ULL) / 8ULL;
    if (cat == CAT_A) {
        unique_rows = (uint64_t)tile_n;
        unique_bytes = unique_rows * 24ULL + (unique_rows + 7ULL) / 8ULL;
        tile_a = (int64_t *)xaligned(tile_n * 8);
        tile_b = (int64_t *)xaligned(tile_n * 8);
        tile_c = (int64_t *)xaligned(tile_n * 8);
        tile_bv = (uint8_t *)xaligned((tile_n + 7) / 8 + 8);
        gen_tile_ab(tile_a, tile_b, tile_c, tile_bv, 0, tile_n);
    }

    Range *parts = (Range *)malloc((size_t)nthreads * sizeof(Range));
    split_range(n, nthreads, parts);

    Worker *ws = (Worker *)calloc((size_t)nthreads, sizeof(Worker));
    pthread_t *ths = (pthread_t *)calloc((size_t)nthreads, sizeof(pthread_t));
    if (!ws || !ths || !parts) abort();

    uint64_t t0 = nsec_now();
    for (int t = 0; t < nthreads; t++) {
        ws[t].tid = t;
        ws[t].nthreads = nthreads;
        ws[t].ncpus = ncpus;
        ws[t].affinity = affinity;
        ws[t].isa = isa_eff;
        ws[t].cat = cat;
        ws[t].sel = sel;
        ws[t].start = parts[t].start;
        ws[t].end = parts[t].end;
        ws[t].tile_n = tile_n;
        ws[t].a = tile_a;
        ws[t].b = tile_b;
        ws[t].c = tile_c;
        ws[t].bv = tile_bv;
        if (nthreads == 1) {
            worker_fn(&ws[t]);
        } else if (pthread_create(&ths[t], NULL, worker_fn, &ws[t]) != 0) {
            perror("pthread_create");
            return 1;
        }
    }
    if (nthreads > 1) {
        for (int t = 0; t < nthreads; t++) pthread_join(ths[t], NULL);
    }
    uint64_t elapsed = nsec_now() - t0;

    Acc tot = acc_identity();
    uint64_t kernel_ns = 0, gen_ns = 0;
    uint64_t part_rows = 0;
    for (int t = 0; t < nthreads; t++) {
        tot = acc_merge(tot, ws[t].acc);
        kernel_ns += ws[t].kernel_ns;
        gen_ns += ws[t].gen_ns;
        part_rows += ws[t].end - ws[t].start;
    }

    g_sink = tot.digest ^ tot.count ^ (uint64_t)tot.min_v ^ (uint64_t)tot.max_v ^ tot.idx_xor;
    uint64_t rss = rss_hwm_bytes();

    uint64_t sum_lo = (uint64_t)tot.sum;
    uint64_t sum_hi = (uint64_t)(tot.sum >> 64);
    double secs = elapsed / 1e9;
    double rps = secs > 0 ? (double)n / secs : 0;
    double gb_logical = (double)(n * 24ULL + (n + 7ULL) / 8ULL) / 1e9 / (secs > 0 ? secs : 1);
    double gb_unique = (double)unique_bytes / 1e9 / (secs > 0 ? secs : 1);

    /* Observable anti-DCE print */
    fprintf(stderr,
            "SINK digest=%016" PRIx64 " count=%" PRIu64 " idx_xor=%016" PRIx64 " sink=%016" PRIx64 "\n",
            tot.digest, tot.count, tot.idx_xor, (uint64_t)g_sink);

    printf("{\n");
    printf("  \"engine\": \"rattle_mt_c\",\n");
    printf("  \"compiler\": \"%s\",\n", compiler);
    printf("  \"category\": \"%s\",\n", cat == CAT_A ? "A" : cat == CAT_C ? "C" : "B");
    printf("  \"isa_requested\": \"%s\",\n", isa_s);
    printf("  \"isa_effective\": \"%s\",\n", isa_name(isa_eff));
    printf("  \"n_logical\": %" PRIu64 ",\n", n);
    printf("  \"n_unique\": %" PRIu64 ",\n", unique_rows);
    printf("  \"unique_bytes\": %" PRIu64 ",\n", unique_bytes);
    printf("  \"threads\": %d,\n", nthreads);
    printf("  \"ncpus_online\": %d,\n", ncpus);
    printf("  \"oversubscribed\": %s,\n", oversub ? "true" : "false");
    printf("  \"tile_rows\": %zu,\n", tile_n);
    printf("  \"sel_threshold\": %u,\n", sel);
    printf("  \"affinity\": %s,\n", affinity ? "true" : "false");
    printf("  \"elapsed_ns\": %" PRIu64 ",\n", elapsed);
    printf("  \"kernel_ns_sum_threads\": %" PRIu64 ",\n", kernel_ns);
    printf("  \"gen_ns_sum_threads\": %" PRIu64 ",\n", gen_ns);
    printf("  \"kernel_ns_avg_thread\": %" PRIu64 ",\n", nthreads ? kernel_ns / (uint64_t)nthreads : 0);
    printf("  \"gen_ns_avg_thread\": %" PRIu64 ",\n", nthreads ? gen_ns / (uint64_t)nthreads : 0);
    printf("  \"seconds\": %.9f,\n", secs);
    printf("  \"logical_rows_per_sec\": %.6f,\n", rps);
    printf("  \"gb_per_sec_logical\": %.6f,\n", gb_logical);
    printf("  \"gb_per_sec_unique\": %.6f,\n", gb_unique);
    printf("  \"count\": %" PRIu64 ",\n", tot.count);
    printf("  \"sum_lo\": %" PRIu64 ",\n", sum_lo);
    printf("  \"sum_hi\": %" PRIu64 ",\n", sum_hi);
    printf("  \"min\": %" PRId64 ",\n", tot.count ? tot.min_v : 0);
    printf("  \"max\": %" PRId64 ",\n", tot.count ? tot.max_v : 0);
    printf("  \"digest\": \"%016" PRIx64 "\",\n", tot.digest);
    printf("  \"idx_xor\": \"%016" PRIx64 "\",\n", tot.idx_xor);
    printf("  \"rows_seen\": %" PRIu64 ",\n", tot.rows_seen);
    printf("  \"partition_rows_sum\": %" PRIu64 ",\n", part_rows);
    printf("  \"partition_ok\": %s,\n", (part_rows == n && tot.rows_seen == n) ? "true" : "false");
    printf("  \"rss_hwm_bytes\": %" PRIu64 ",\n", rss);
    printf("  \"volatile_sink\": \"%016" PRIx64 "\",\n", (uint64_t)g_sink);
    printf("  \"verified_kernel_boundary\": \"per-tile scalar/AVX2/AVX-512 filter+project\",\n");
    printf("  \"unverified_orchestration\": true\n");
    printf("}\n");

    free(ws); free(ths); free(parts);
    free(tile_a); free(tile_b); free(tile_c); free(tile_bv);
    return (part_rows == n && tot.rows_seen == n) ? 0 : 1;
}
