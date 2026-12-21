#define _GNU_SOURCE
#include "dataset.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

void *rtnb_alloc64(size_t bytes) {
    if (bytes == 0) bytes = 64;
    void *p = NULL;
    if (posix_memalign(&p, 64, (bytes + 63) & ~(size_t)63) != 0) return NULL;
    return p;
}

void rtnb_free64(void *p) { free(p); }

static int read_file(const char *path, uint8_t **out, size_t *sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long n = ftell(f);
    if (n < RTNB_HEADER_SIZE) { fclose(f); return -1; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t *buf = (uint8_t *)rtnb_alloc64((size_t)n);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        rtnb_free64(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out = buf;
    *sz = (size_t)n;
    return 0;
}

int dataset_load(const char *path, Dataset *ds) {
    memset(ds, 0, sizeof(*ds));
    if (read_file(path, &ds->file_bytes, &ds->file_size) != 0) return -1;
    memcpy(&ds->h, ds->file_bytes, sizeof(DatasetHeader));
    if (ds->h.magic != RTNB_MAGIC || ds->h.version != RTNB_VERSION) return -2;
    size_t n = (size_t)ds->h.n;
    if (n == 0 || (n % 64) != 0) return -3;
    size_t off_a = RTNB_HEADER_SIZE;
    size_t off_b = off_a + n * 8;
    size_t off_c = off_b + n * 8;
    size_t off_v = off_c + n * 8;
    size_t vlen = rtnb_valid_nbytes(n);
    size_t plen = rtnb_packed_nbytes(n);

    ds->a = (int64_t *)rtnb_alloc64(n * 8);
    ds->b = (int64_t *)rtnb_alloc64(n * 8);
    ds->c = (int64_t *)rtnb_alloc64(n * 8);
    ds->valid = (uint8_t *)rtnb_alloc64(vlen);
    ds->packed = (uint8_t *)rtnb_alloc64(plen);
    ds->out_i64 = (int64_t *)rtnb_alloc64(n * 8);
    ds->out_u32 = (uint32_t *)rtnb_alloc64(n * 4);
    ds->w5_tmp = (uint32_t *)rtnb_alloc64(n * 4);
    ds->w6_page = (uint8_t *)rtnb_alloc64(rtnb_page_bytes(ds->h.page_rows));
    if (!ds->a || !ds->b || !ds->c || !ds->valid || !ds->packed || !ds->out_i64 || !ds->out_u32
        || !ds->w5_tmp || !ds->w6_page) {
        dataset_free(ds);
        return -4;
    }
    memcpy(ds->a, ds->file_bytes + off_a, n * 8);
    memcpy(ds->b, ds->file_bytes + off_b, n * 8);
    memcpy(ds->c, ds->file_bytes + off_c, n * 8);
    memcpy(ds->valid, ds->file_bytes + off_v, vlen);
    memcpy(ds->packed, ds->file_bytes + ds->h.packed_off, plen);
    ds->zlib = ds->file_bytes + ds->h.zlib_off;
    return 0;
}

void dataset_free(Dataset *ds) {
    rtnb_free64(ds->a);
    rtnb_free64(ds->b);
    rtnb_free64(ds->c);
    rtnb_free64(ds->valid);
    rtnb_free64(ds->packed);
    rtnb_free64(ds->out_i64);
    rtnb_free64(ds->out_u32);
    rtnb_free64(ds->w5_tmp);
    rtnb_free64(ds->w6_page);
    rtnb_free64(ds->file_bytes);
    memset(ds, 0, sizeof(*ds));
}
