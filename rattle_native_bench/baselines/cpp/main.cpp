#include "kernels.hpp"
#include "../c/inflate.h"
#include "../common/dataset.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <time.h>

static long vmhwm_kb() {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmHWM:", 6) == 0) {
            kb = std::strtol(line + 6, nullptr, 10);
            break;
        }
    }
    fclose(f);
    return kb;
}

static long ru_maxrss_kb() {
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return ru.ru_maxrss;
}

static double now_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<double>(t.tv_sec) * 1e9 + static_cast<double>(t.tv_nsec);
}

static int write_result(const char *path, uint64_t count, uint64_t extra, const void *payload, size_t nbytes) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    auto wu = [&](uint64_t v) {
        unsigned char b[8];
        for (int i = 0; i < 8; i++) b[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xff);
        fwrite(b, 1, 8, f);
    };
    wu(count);
    wu(extra);
    if (nbytes && fwrite(payload, 1, nbytes, f) != nbytes) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    const char *workload = nullptr;
    const char *dataset = nullptr;
    const char *output = nullptr;
    const char *inflater = "auto";
    int warmup = 3, trials = 15;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--workload") && i + 1 < argc) workload = argv[++i];
        else if (!std::strcmp(argv[i], "--dataset") && i + 1 < argc) dataset = argv[++i];
        else if (!std::strcmp(argv[i], "--output") && i + 1 < argc) output = argv[++i];
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--trials") && i + 1 < argc) trials = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--inflater") && i + 1 < argc) inflater = argv[++i];
    }
    if (!workload || !dataset || !output) return 2;
    if (!std::strcmp(inflater, "auto")) inflater = inflate_auto_name();
    if (!std::strcmp(workload, "W6_compressed") && !inflate_has(inflater)) {
        std::printf("{\"status\":\"SKIPPED\",\"reason\":\"decompressor %s not available\",\"isa\":\"cxx20\","
                    "\"timing_scope\":\"kernel_only\",\"decompressor\":\"%s\"}\n", inflater, inflater);
        return 0;
    }

    Dataset ds{};
    if (dataset_load(dataset, &ds) != 0) return 3;
    const size_t n = static_cast<size_t>(ds.h.n);
    auto a = std::span<const int64_t>(ds.a, n);
    auto b = std::span<const int64_t>(ds.b, n);
    auto valid = std::span<const uint8_t>(ds.valid, rtnb_valid_nbytes(n));
    auto packed = std::span<const uint8_t>(ds.packed, rtnb_packed_nbytes(n));
    auto out64 = std::span<int64_t>(ds.out_i64, n);
    auto out32 = std::span<uint32_t>(ds.out_u32, n);

    size_t count = 0;
    uint64_t extra = 0;
    size_t payload_bytes = 0;
    const void *payload = nullptr;
    std::vector<double> samples(static_cast<size_t>(trials));

    for (int r = 0; r < warmup + trials; r++) {
        double t0 = now_ns();
        extra = 0;
        if (!std::strcmp(workload, "W1_numerical")) {
            count = rnb::w1(a, b, out64);
            payload = ds.out_i64;
            payload_bytes = count * 8;
        } else if (!std::strcmp(workload, "W2_filter")) {
            count = rnb::w2(a, valid, ds.h.lo, ds.h.hi, out64);
            payload = ds.out_i64;
            payload_bytes = count * 8;
        } else if (!std::strcmp(workload, "W3_cond_arith")) {
            count = rnb::w3(a, b, valid, ds.h.thresh, out64);
            payload = ds.out_i64;
            payload_bytes = count * 8;
        } else if (!std::strcmp(workload, "W4_reduction")) {
            count = rnb::w4(a, valid, ds.h.thresh, out64);
            payload = ds.out_i64;
            payload_bytes = 32;
        } else if (!std::strcmp(workload, "W5_bitmanip")) {
            count = rnb::w5(packed, valid, n, out32, std::span<uint32_t>(ds.w5_tmp, n), &extra);
            payload = ds.out_u32;
            payload_bytes = count * 4;
        } else if (!std::strcmp(workload, "W6_compressed")) {
            count = rnb::w6(ds.zlib, static_cast<size_t>(ds.h.zlib_len), ds.h.n_pages, ds.h.page_rows,
                            ds.h.thresh, out64, ds.w6_page, inflater);
            payload = ds.out_i64;
            payload_bytes = count * 8;
        } else {
            return 5;
        }
        double t1 = now_ns();
        if (r >= warmup) samples[static_cast<size_t>(r - warmup)] = t1 - t0;
    }
    if (write_result(output, count, extra, payload, payload_bytes) != 0) return 6;
    std::printf("{\"status\":\"ok\",\"isa\":\"cxx20\",\"inflater\":\"%s\",\"decompressor\":\"%s\","
                "\"timing_scope\":\"kernel_only\",\"count\":%zu,\"extra\":%llu,"
                "\"vmhwm_kb\":%ld,\"ru_maxrss_kb\":%ld,\"ns\":[",
                inflater,
                std::strcmp(workload, "W6_compressed") == 0 ? inflater : "none",
                count, static_cast<unsigned long long>(extra), vmhwm_kb(), ru_maxrss_kb());
    for (int i = 0; i < trials; i++) {
        if (i) std::putchar(',');
        std::printf("%.1f", samples[static_cast<size_t>(i)]);
    }
    std::printf("]}\n");
    dataset_free(&ds);
    return 0;
}
