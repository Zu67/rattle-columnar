/* Hand-optimized C++20 baseline: identical Acc semantics, std::thread orchestration.
 * Inner kernels are the same C AVX2/AVX-512 implementations (kernels.c) for bit-exact
 * aggregates; the UNVERIFIED piece compared here is C++ thread launch + joining.
 */
#include "../engine/kernels.h"
#include <getopt.h>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <time.h>

static volatile uint64_t g_sink;

static uint64_t nsec_now() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

struct Worker {
    int tid{}, ncpus{}, affinity{}, isa{}, cat{};
    uint32_t sel{};
    uint64_t start{}, end{};
    size_t tile_n{};
    const int64_t *a{}, *b{}, *c{};
    const uint8_t *bv{};
    Acc acc{};
    uint64_t kernel_ns{}, gen_ns{};
};

static void run_worker(Worker *w) {
    if (w->affinity) set_affinity(w->tid % (w->ncpus > 0 ? w->ncpus : 1));
    w->acc = acc_identity();
    if (w->cat == CAT_A) {
        auto t0 = nsec_now();
        repeated_ab(w->a, w->b, w->c, w->bv, w->tile_n, w->start, w->end, w->isa, &w->acc);
        w->kernel_ns = nsec_now() - t0;
    } else if (w->cat == CAT_B) {
        stream_ab(w->start, w->end, w->isa, &w->acc, &w->kernel_ns, &w->gen_ns);
    } else {
        stream_c(w->start, w->end, w->sel, w->isa, &w->acc, &w->kernel_ns, &w->gen_ns);
    }
}

int main(int argc, char **argv) {
    std::string cat_s = "B", isa_s = "auto", compiler = "clang++";
    uint64_t n = 10000000ULL;
    int nthreads = 1, affinity = 1;
    size_t tile_n = 65536;
    uint32_t sel = 1250;
    static option opts[] = {
        {"cat", required_argument, nullptr, 'c'},
        {"n", required_argument, nullptr, 'n'},
        {"threads", required_argument, nullptr, 't'},
        {"isa", required_argument, nullptr, 'i'},
        {"tile", required_argument, nullptr, 'T'},
        {"sel", required_argument, nullptr, 's'},
        {"affinity", required_argument, nullptr, 'a'},
        {"compiler", required_argument, nullptr, 'C'},
        {nullptr, 0, nullptr, 0},
    };
    int opt;
    while ((opt = getopt_long(argc, argv, "c:n:t:i:T:s:a:C:", opts, nullptr)) != -1) {
        switch (opt) {
        case 'c': cat_s = optarg; break;
        case 'n': n = strtoull(optarg, nullptr, 10); break;
        case 't': nthreads = atoi(optarg); break;
        case 'i': isa_s = optarg; break;
        case 'T': tile_n = (size_t)strtoull(optarg, nullptr, 10); break;
        case 's': sel = (uint32_t)atoi(optarg); break;
        case 'a': affinity = atoi(optarg); break;
        case 'C': compiler = optarg; break;
        default: return 2;
        }
    }
    if (nthreads < 1) nthreads = 1;
    tile_n = (tile_n + 7) & ~size_t{7};
    int cat = (cat_s[0] == 'A' || cat_s[0] == 'a') ? CAT_A : (cat_s[0] == 'C' || cat_s[0] == 'c') ? CAT_C : CAT_B;
    int isa = ISA_AUTO;
    if (isa_s == "scalar") isa = ISA_SCALAR;
    else if (isa_s == "avx2") isa = ISA_AVX2;
    else if (isa_s == "avx512") isa = ISA_AVX512;
    int isa_eff = isa == ISA_AUTO ? detect_isa() : isa;
    int ncpus = n_online_cpus();

    int64_t *ta = nullptr, *tb = nullptr, *tc = nullptr;
    uint8_t *tbv = nullptr;
    uint64_t unique_rows = n, unique_bytes = n * 24 + (n + 7) / 8;
    if (cat == CAT_A) {
        unique_rows = tile_n;
        unique_bytes = unique_rows * 24 + (unique_rows + 7) / 8;
        ta = (int64_t *)xaligned(tile_n * 8);
        tb = (int64_t *)xaligned(tile_n * 8);
        tc = (int64_t *)xaligned(tile_n * 8);
        tbv = (uint8_t *)xaligned((tile_n + 7) / 8 + 8);
        gen_tile_ab(ta, tb, tc, tbv, 0, tile_n);
    }

    std::vector<Range> parts(nthreads);
    split_range(n, nthreads, parts.data());
    std::vector<Worker> ws(nthreads);
    auto t0 = nsec_now();
    std::vector<std::thread> ths;
    ths.reserve((size_t)nthreads);
    for (int t = 0; t < nthreads; t++) {
        ws[t].tid = t;
        ws[t].ncpus = ncpus;
        ws[t].affinity = affinity;
        ws[t].isa = isa_eff;
        ws[t].cat = cat;
        ws[t].sel = sel;
        ws[t].start = parts[t].start;
        ws[t].end = parts[t].end;
        ws[t].tile_n = tile_n;
        ws[t].a = ta;
        ws[t].b = tb;
        ws[t].c = tc;
        ws[t].bv = tbv;
        if (nthreads == 1) run_worker(&ws[t]);
        else ths.emplace_back(run_worker, &ws[t]);
    }
    for (auto &th : ths) th.join();
    uint64_t elapsed = nsec_now() - t0;

    Acc tot = acc_identity();
    uint64_t kernel_ns = 0, gen_ns = 0, part_rows = 0;
    for (int t = 0; t < nthreads; t++) {
        tot = acc_merge(tot, ws[t].acc);
        kernel_ns += ws[t].kernel_ns;
        gen_ns += ws[t].gen_ns;
        part_rows += ws[t].end - ws[t].start;
    }
    g_sink = tot.digest ^ tot.count ^ tot.idx_xor;
    fprintf(stderr, "SINK digest=%016" PRIx64 " count=%" PRIu64 " sink=%016" PRIx64 "\n",
            tot.digest, tot.count, (uint64_t)g_sink);
    double secs = elapsed / 1e9;
    printf("{\n  \"engine\": \"rattle_mt_cpp20\",\n  \"compiler\": \"%s\",\n  \"category\": \"%s\",\n",
           compiler.c_str(), cat == CAT_A ? "A" : cat == CAT_C ? "C" : "B");
    printf("  \"isa_effective\": \"%s\",\n  \"n_logical\": %" PRIu64 ",\n  \"n_unique\": %" PRIu64 ",\n",
           isa_name(isa_eff), n, unique_rows);
    printf("  \"unique_bytes\": %" PRIu64 ",\n  \"threads\": %d,\n  \"oversubscribed\": %s,\n",
           unique_bytes, nthreads, nthreads > ncpus ? "true" : "false");
    printf("  \"elapsed_ns\": %" PRIu64 ",\n  \"seconds\": %.9f,\n  \"logical_rows_per_sec\": %.6f,\n",
           elapsed, secs, secs > 0 ? n / secs : 0.0);
    printf("  \"kernel_ns_sum_threads\": %" PRIu64 ",\n  \"gen_ns_sum_threads\": %" PRIu64 ",\n", kernel_ns, gen_ns);
    printf("  \"count\": %" PRIu64 ",\n  \"sum_lo\": %" PRIu64 ",\n  \"sum_hi\": %" PRIu64 ",\n",
           tot.count, (uint64_t)tot.sum, (uint64_t)(tot.sum >> 64));
    printf("  \"min\": %" PRId64 ",\n  \"max\": %" PRId64 ",\n  \"digest\": \"%016" PRIx64 "\",\n",
           tot.count ? tot.min_v : 0, tot.count ? tot.max_v : 0, tot.digest);
    printf("  \"idx_xor\": \"%016" PRIx64 "\",\n  \"rows_seen\": %" PRIu64 ",\n  \"partition_ok\": %s,\n",
           tot.idx_xor, tot.rows_seen, (part_rows == n && tot.rows_seen == n) ? "true" : "false");
    printf("  \"rss_hwm_bytes\": %" PRIu64 ",\n  \"volatile_sink\": \"%016" PRIx64 "\",\n  \"unverified_orchestration\": true\n}\n",
           rss_hwm_bytes(), (uint64_t)g_sink);
    free(ta); free(tb); free(tc); free(tbv);
    return (part_rows == n && tot.rows_seen == n) ? 0 : 1;
}
