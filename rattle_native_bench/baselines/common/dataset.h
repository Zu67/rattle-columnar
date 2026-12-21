#ifndef RATTLE_NATIVE_BENCH_DATASET_H
#define RATTLE_NATIVE_BENCH_DATASET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RTNB_MAGIC 0x424E5452u
#define RTNB_VERSION 1
#define RTNB_HEADER_SIZE 128

typedef struct {
    uint32_t magic;
    uint16_t version;
    uint16_t kind;
    uint64_t n;
    int64_t lo;
    int64_t hi;
    int64_t thresh;
    uint64_t seed;
    uint32_t n_pages;
    uint32_t page_rows;
    uint64_t packed_off;
    uint64_t zlib_off;
    uint64_t zlib_len;
} DatasetHeader;
#ifdef __cplusplus
static_assert(sizeof(DatasetHeader) == 80, "DatasetHeader must match the 80-byte packed RTNB prefix");
#else
_Static_assert(sizeof(DatasetHeader) == 80, "DatasetHeader must match the 80-byte packed RTNB prefix");
#endif

typedef struct {
    DatasetHeader h;
    int64_t *a; /* 64-byte aligned copies */
    int64_t *b;
    int64_t *c;
    uint8_t *valid;
    uint8_t *packed;
    uint8_t *zlib;
    int64_t *out_i64;
    uint32_t *out_u32;
    uint32_t *w5_tmp;   /* hoist W5 unpack scratch outside the timed loop */
    uint8_t *w6_page;   /* hoist W6 inflate tile outside the timed loop */
    size_t file_size;
    uint8_t *file_bytes; /* original mapping / malloc of file */
} Dataset;

int dataset_load(const char *path, Dataset *ds);
void dataset_free(Dataset *ds);

static inline size_t rtnb_valid_nbytes(size_t n) { return (n + 7) / 8; }
static inline size_t rtnb_packed_nbytes(size_t n) { return (n / 4) * 5; }
static inline size_t rtnb_page_bytes(size_t page_rows) {
    return page_rows * 24 + page_rows / 8;
}
static inline int rtnb_bit_valid(const uint8_t *bm, size_t i) {
    return (bm[i >> 3] >> (i & 7)) & 1;
}

void *rtnb_alloc64(size_t bytes);
void rtnb_free64(void *p);

#ifdef __cplusplus
}
#endif

#endif
