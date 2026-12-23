#ifndef RATTLE_TRILLION_KERNELS_H
#define RATTLE_TRILLION_KERNELS_H
#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

enum IsaKind { ISA_SCALAR = 0, ISA_AVX2 = 1, ISA_AVX512 = 2, ISA_AUTO = 3 };
enum CatKind { CAT_A = 0, CAT_B = 1, CAT_C = 2 };

int detect_isa(void);
const char *isa_name(int isa);

void gen_tile_ab(int64_t *a, int64_t *b, int64_t *c, uint8_t *bv, uint64_t row0, size_t n);
void gen_tile_c(int64_t *a, int64_t *b, int32_t *c32, uint8_t *bv, uint64_t row0, size_t n);

void kernel_ab(const int64_t *a, const int64_t *b, const int64_t *c, const uint8_t *bv,
               uint64_t logical0, size_t n, int isa, Acc *acc);
void kernel_c(const int64_t *a, const int64_t *b, const int32_t *c32, const uint8_t *bv,
              uint64_t logical0, size_t n, uint32_t sel, int isa, Acc *acc);

/* Streaming unique-row kernels: generate+filter+reduce from global indices. */
void stream_ab(uint64_t start, uint64_t end, int isa, Acc *acc, uint64_t *kernel_ns, uint64_t *gen_ns);
void stream_c(uint64_t start, uint64_t end, uint32_t sel, int isa, Acc *acc, uint64_t *kernel_ns, uint64_t *gen_ns);

/* Category A: resident tile of unique rows [0, tile_n), logical indices [log_start, log_end). */
void repeated_ab(const int64_t *a, const int64_t *b, const int64_t *c, const uint8_t *bv,
                 size_t tile_n, uint64_t log_start, uint64_t log_end, int isa, Acc *acc);

#ifdef __cplusplus
}
#endif
#endif
