#ifndef RATTLE_NATIVE_BENCH_KERNELS_H
#define RATTLE_NATIVE_BENCH_KERNELS_H

#include <stddef.h>
#include <stdint.h>
#include "../common/dataset.h"

typedef struct {
    const int64_t *a;
    const int64_t *b;
    const int64_t *c;
    const uint8_t *valid;
    const uint8_t *packed;
    const uint8_t *zlib;
    size_t zlib_len;
    size_t n;
    int64_t lo, hi, thresh;
    uint32_t n_pages, page_rows;
    uint32_t *w5_tmp;
    uint8_t *w6_page;
} KernelIn;

size_t kernel_w1(const KernelIn *in, int64_t *out);
size_t kernel_w2(const KernelIn *in, int64_t *out);
size_t kernel_w3(const KernelIn *in, int64_t *out);
size_t kernel_w4(const KernelIn *in, int64_t *out); /* writes 4 x i64, returns 4 */
size_t kernel_w5(const KernelIn *in, uint32_t *out, uint64_t *popcount);
size_t kernel_w6(const KernelIn *in, int64_t *out, const char *inflater);

const char *kernel_isa_name(void);
int kernel_isa_available(void);

#endif
