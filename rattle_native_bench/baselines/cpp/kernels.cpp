#include "kernels.hpp"
#include "../c/inflate.h"
#include "../common/dataset.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <span>

namespace rnb {
namespace {

inline uint64_t horner(uint64_t x, uint64_t b) {
    return ((x * 3ull + 5ull) * x + 7ull) * x + b;
}

inline int bit_valid(std::span<const uint8_t> bm, size_t i) {
    return (bm[i >> 3] >> (i & 7)) & 1;
}

}  // namespace

size_t w1(std::span<const int64_t> a, std::span<const int64_t> b, std::span<int64_t> out) {
    const size_t n = a.size();
    const int64_t *ap = a.data();
    const int64_t *bp = b.data();
    int64_t *op = out.data();
    for (size_t i = 0; i < n; ++i) {
        op[i] = static_cast<int64_t>(horner(static_cast<uint64_t>(ap[i]), static_cast<uint64_t>(bp[i])));
    }
    return n;
}

size_t w2(std::span<const int64_t> a, std::span<const uint8_t> valid, int64_t lo, int64_t hi,
          std::span<int64_t> out) {
    size_t w = 0;
    const size_t n = a.size();
    const int64_t *ap = a.data();
    int64_t *op = out.data();
    for (size_t i = 0; i < n; ++i) {
        int64_t ai = ap[i];
        int keep = bit_valid(valid, i) & (ai > lo) & (ai < hi);
        op[w] = ai;
        w += static_cast<size_t>(keep);
    }
    return w;
}

size_t w3(std::span<const int64_t> a, std::span<const int64_t> b, std::span<const uint8_t> valid,
          int64_t thresh, std::span<int64_t> out) {
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        int keep = bit_valid(valid, i) & (a[i] > thresh);
        uint64_t proj = static_cast<uint64_t>(a[i]) * 3ull + static_cast<uint64_t>(b[i]);
        out[i] = static_cast<int64_t>(proj & static_cast<uint64_t>(-static_cast<int64_t>(keep)));
    }
    return n;
}

size_t w4(std::span<const int64_t> a, std::span<const uint8_t> valid, int64_t thresh,
          std::span<int64_t> out) {
    uint64_t sum = 0, count = 0;
    int64_t mn = std::numeric_limits<int64_t>::max();
    int64_t mx = std::numeric_limits<int64_t>::min();
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        int64_t ai = a[i];
        int keep = bit_valid(valid, i) & (ai > thresh);
        uint64_t mask = static_cast<uint64_t>(-static_cast<int64_t>(keep));
        sum += static_cast<uint64_t>(ai) & mask;
        count += static_cast<uint64_t>(keep);
        if (keep) {
            mn = std::min(mn, ai);
            mx = std::max(mx, ai);
        }
    }
    if (count == 0) {
        mn = std::numeric_limits<int64_t>::max();
        mx = std::numeric_limits<int64_t>::min();
    }
    out[0] = static_cast<int64_t>(sum);
    out[1] = mn;
    out[2] = mx;
    out[3] = static_cast<int64_t>(count);
    return 4;
}

size_t w5(std::span<const uint8_t> packed, std::span<const uint8_t> valid, size_t n,
          std::span<uint32_t> out, uint64_t *popcount) {
    const size_t nbytes = (n + 7) / 8;
    uint64_t pop = 0;
    size_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t w;
        std::memcpy(&w, valid.data() + i, 8);
        pop += static_cast<uint64_t>(__builtin_popcountll(w));
    }
    for (; i < nbytes; ++i) pop += static_cast<uint64_t>(__builtin_popcount(valid[i]));
    size_t spare = nbytes * 8 - n;
    if (spare) {
        uint8_t last = valid[nbytes - 1];
        uint8_t mask = static_cast<uint8_t>((1u << (8 - spare)) - 1u);
        pop -= static_cast<uint64_t>(__builtin_popcount(last & static_cast<uint8_t>(~mask)));
    }
    *popcount = pop;

    auto *tmp = static_cast<uint32_t *>(rtnb_alloc64(n * 4));
    if (!tmp) return 0;
    const size_t groups = n >> 2;
    for (size_t g = 0; g < groups; ++g) {
        size_t bi = g * 5, vi = g << 2;
        uint32_t b0 = packed[bi], b1 = packed[bi + 1], b2 = packed[bi + 2];
        uint32_t b3 = packed[bi + 3], b4 = packed[bi + 4];
        tmp[vi]     = b0 | ((b1 & 0x03) << 8);
        tmp[vi + 1] = (b1 >> 2) | ((b2 & 0x0F) << 6);
        tmp[vi + 2] = (b2 >> 4) | ((b3 & 0x3F) << 4);
        tmp[vi + 3] = (b3 >> 6) | (b4 << 2);
    }
    size_t w = 0;
    for (size_t r = 0; r < n; ++r) {
        int keep = bit_valid(valid, r);
        out[w] = tmp[r];
        w += static_cast<size_t>(keep);
    }
    rtnb_free64(tmp);
    return w;
}

size_t w6(const uint8_t *zlib, size_t zlib_len, uint32_t n_pages, uint32_t page_rows, int64_t thresh,
          std::span<int64_t> out, const char *inflater) {
    const size_t pb = page_rows * 24 + page_rows / 8;
    auto *scratch = static_cast<uint8_t *>(rtnb_alloc64(pb));
    if (!scratch) return 0;
    size_t pos = 0, w = 0;
    for (uint32_t p = 0; p < n_pages; ++p) {
        if (pos + 4 > zlib_len) break;
        uint32_t clen;
        std::memcpy(&clen, zlib + pos, 4);
        pos += 4;
        if (pos + clen > zlib_len) break;
        if (inflate_page(inflater, zlib + pos, clen, scratch, pb) != 0) {
            rtnb_free64(scratch);
            return 0;
        }
        pos += clen;
        auto *a = reinterpret_cast<const int64_t *>(scratch);
        auto *b = reinterpret_cast<const int64_t *>(scratch + page_rows * 8);
        const uint8_t *valid = scratch + page_rows * 24;
        for (size_t i = 0; i < page_rows; ++i) {
            int64_t ai = a[i];
            int keep = ((valid[i >> 3] >> (i & 7)) & 1) & (ai > thresh);
            out[w] = static_cast<int64_t>(static_cast<uint64_t>(ai) * 3ull + static_cast<uint64_t>(b[i]));
            w += static_cast<size_t>(keep);
        }
    }
    rtnb_free64(scratch);
    return w;
}

}  // namespace rnb
