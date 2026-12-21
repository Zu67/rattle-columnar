#define _GNU_SOURCE
#include "kernels.h"
#include "inflate.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

const char *kernel_isa_name(void) { return "scalar_autovec"; }
int kernel_isa_available(void) { return 1; }

static inline uint64_t horner_u64(uint64_t x, uint64_t b) {
    return ((x * 3ULL + 5ULL) * x + 7ULL) * x + b;
}

size_t kernel_w1(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const int64_t *restrict b = in->b;
    const size_t n = in->n;
    for (size_t i = 0; i < n; i++) {
        out[i] = (int64_t)horner_u64((uint64_t)a[i], (uint64_t)b[i]);
    }
    return n;
}

size_t kernel_w2(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const uint8_t *restrict valid = in->valid;
    const int64_t lo = in->lo, hi = in->hi;
    size_t w = 0;
    const size_t n = in->n;
    /* Branchless write + increment: expert scalar when selectivity is mid. */
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int keep = rtnb_bit_valid(valid, i) & (ai > lo) & (ai < hi);
        out[w] = ai;
        w += (size_t)keep;
    }
    return w;
}

size_t kernel_w3(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const int64_t *restrict b = in->b;
    const uint8_t *restrict valid = in->valid;
    const int64_t thresh = in->thresh;
    const size_t n = in->n;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int keep = rtnb_bit_valid(valid, i) & (ai > thresh);
        uint64_t proj = (uint64_t)ai * 3ULL + (uint64_t)b[i];
        /* Branchless select: keep ? proj : 0 */
        out[i] = (int64_t)(proj & (uint64_t)(-(int64_t)keep));
    }
    return n;
}

size_t kernel_w4(const KernelIn *in, int64_t *restrict out) {
    const int64_t *restrict a = in->a;
    const uint8_t *restrict valid = in->valid;
    const int64_t thresh = in->thresh;
    const size_t n = in->n;
    uint64_t sum = 0;
    int64_t mn = INT64_MAX;
    int64_t mx = INT64_MIN;
    uint64_t count = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int keep = rtnb_bit_valid(valid, i) & (ai > thresh);
        uint64_t mask = (uint64_t)(-(int64_t)keep);
        sum += (uint64_t)ai & mask;
        count += (uint64_t)keep;
        if (keep) {
            if (ai < mn) mn = ai;
            if (ai > mx) mx = ai;
        }
    }
    if (count == 0) {
        mn = INT64_MAX;
        mx = INT64_MIN;
    }
    out[0] = (int64_t)sum;
    out[1] = mn;
    out[2] = mx;
    out[3] = (int64_t)count;
    return 4;
}

static void unpack_u10_n(const uint8_t *packed, size_t n, uint32_t *out) {
    size_t groups = n >> 2;
    for (size_t g = 0; g < groups; g++) {
        size_t bi = g * 5, vi = g << 2;
        uint32_t b0 = packed[bi], b1 = packed[bi + 1], b2 = packed[bi + 2];
        uint32_t b3 = packed[bi + 3], b4 = packed[bi + 4];
        out[vi]     = b0 | ((b1 & 0x03) << 8);
        out[vi + 1] = (b1 >> 2) | ((b2 & 0x0F) << 6);
        out[vi + 2] = (b2 >> 4) | ((b3 & 0x3F) << 4);
        out[vi + 3] = (b3 >> 6) | (b4 << 2);
    }
}

size_t kernel_w5(const KernelIn *in, uint32_t *restrict out, uint64_t *popcount) {
    const size_t n = in->n;
    const size_t nbytes = rtnb_valid_nbytes(n);
    uint64_t pop = 0;
    size_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t w;
        memcpy(&w, in->valid + i, 8);
        pop += (uint64_t)__builtin_popcountll(w);
    }
    for (; i < nbytes; i++) pop += (uint64_t)__builtin_popcount((unsigned)in->valid[i]);
    /* Mask off padding bits past n. */
    size_t spare = nbytes * 8 - n;
    if (spare) {
        uint8_t last = in->valid[nbytes - 1];
        uint8_t mask = (uint8_t)((1u << (8 - spare)) - 1u);
        pop -= (uint64_t)__builtin_popcount((unsigned)(last & (uint8_t)~mask));
    }
    *popcount = pop;

    uint32_t *tmp = (uint32_t *)rtnb_alloc64(n * 4);
    if (!tmp) return 0;
    unpack_u10_n(in->packed, n, tmp);
    size_t w = 0;
    for (size_t r = 0; r < n; r++) {
        int keep = rtnb_bit_valid(in->valid, r);
        out[w] = tmp[r];
        w += (size_t)keep;
    }
    rtnb_free64(tmp);
    return w;
}

static size_t filter_project_page(
    const uint8_t *page, size_t page_rows, int64_t thresh, int64_t *out, size_t w
) {
    const int64_t *a = (const int64_t *)page;
    const int64_t *b = (const int64_t *)(page + page_rows * 8);
    const uint8_t *valid = page + page_rows * 24;
    for (size_t i = 0; i < page_rows; i++) {
        int64_t ai = a[i];
        int keep = rtnb_bit_valid(valid, i) & (ai > thresh);
        out[w] = (int64_t)((uint64_t)ai * 3ULL + (uint64_t)b[i]);
        w += (size_t)keep;
    }
    return w;
}

size_t kernel_w6(const KernelIn *in, int64_t *restrict out, const char *inflater) {
    const uint32_t page_rows = in->page_rows;
    const size_t pb = rtnb_page_bytes(page_rows);
    uint8_t *scratch = (uint8_t *)rtnb_alloc64(pb);
    if (!scratch) return 0;
    size_t pos = 0;
    size_t w = 0;
    const uint8_t *stream = in->zlib;
    for (uint32_t p = 0; p < in->n_pages; p++) {
        if (pos + 4 > in->zlib_len) break;
        uint32_t clen;
        memcpy(&clen, stream + pos, 4);
        pos += 4;
        if (pos + clen > in->zlib_len) break;
        if (inflate_page(inflater, stream + pos, clen, scratch, pb) != 0) {
            rtnb_free64(scratch);
            return 0;
        }
        pos += clen;
        w = filter_project_page(scratch, page_rows, in->thresh, out, w);
    }
    rtnb_free64(scratch);
    return w;
}
