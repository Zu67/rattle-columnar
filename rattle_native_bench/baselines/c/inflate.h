#ifndef RATTLE_NATIVE_BENCH_INFLATE_H
#define RATTLE_NATIVE_BENCH_INFLATE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int inflate_has(const char *name);
const char *inflate_auto_name(void);
int inflate_page(const char *name, const uint8_t *src, size_t slen, uint8_t *dst, size_t dlen);

#ifdef __cplusplus
}
#endif

#endif
