#define _GNU_SOURCE
#include "inflate.h"

#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <zlib.h>

/* libdeflate ABI (no header required). */
typedef struct libdeflate_decompressor libdeflate_decompressor;
typedef int libdeflate_result;
typedef libdeflate_decompressor *(*ld_alloc_fn)(void);
typedef void (*ld_free_fn)(libdeflate_decompressor *);
typedef libdeflate_result (*ld_zlib_fn)(
    libdeflate_decompressor *, const void *, size_t, void *, size_t, size_t *);

typedef int (*zng_uncompress_fn)(unsigned char *, unsigned long *, const unsigned char *, unsigned long);

static int g_init;
static void *g_ld_handle;
static void *g_zng_handle;
static ld_alloc_fn g_ld_alloc;
static ld_free_fn g_ld_free;
static ld_zlib_fn g_ld_zlib;
static zng_uncompress_fn g_zng_uncompress;
static libdeflate_decompressor *g_ld;

static void inflate_init(void) {
    if (g_init) return;
    g_init = 1;
    g_ld_handle = dlopen("libdeflate.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!g_ld_handle) g_ld_handle = dlopen("libdeflate.so", RTLD_LAZY | RTLD_LOCAL);
    if (g_ld_handle) {
        g_ld_alloc = (ld_alloc_fn)dlsym(g_ld_handle, "libdeflate_alloc_decompressor");
        g_ld_free = (ld_free_fn)dlsym(g_ld_handle, "libdeflate_free_decompressor");
        g_ld_zlib = (ld_zlib_fn)dlsym(g_ld_handle, "libdeflate_zlib_decompress");
        if (g_ld_alloc && g_ld_zlib) g_ld = g_ld_alloc();
    }
    g_zng_handle = dlopen("libz-ng.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (!g_zng_handle) g_zng_handle = dlopen("libz-ng.so", RTLD_LAZY | RTLD_LOCAL);
    if (g_zng_handle) {
        g_zng_uncompress = (zng_uncompress_fn)dlsym(g_zng_handle, "zng_uncompress");
        if (!g_zng_uncompress)
            g_zng_uncompress = (zng_uncompress_fn)dlsym(g_zng_handle, "uncompress");
    }
}

int inflate_has(const char *name) {
    inflate_init();
    if (strcmp(name, "zlib") == 0) return 1;
    if (strcmp(name, "libdeflate") == 0) return g_ld != NULL;
    if (strcmp(name, "zlib-ng") == 0) return g_zng_uncompress != NULL;
    return 0;
}

const char *inflate_auto_name(void) {
    inflate_init();
    if (g_ld) return "libdeflate";
    if (g_zng_uncompress) return "zlib-ng";
    return "zlib";
}

int inflate_page(const char *name, const uint8_t *src, size_t slen, uint8_t *dst, size_t dlen) {
    inflate_init();
    if (strcmp(name, "auto") == 0) name = inflate_auto_name();
    if (strcmp(name, "libdeflate") == 0) {
        if (!g_ld) return -1;
        size_t actual = 0;
        if (g_ld_zlib(g_ld, src, slen, dst, dlen, &actual) != 0 || actual != dlen) return -1;
        return 0;
    }
    if (strcmp(name, "zlib-ng") == 0) {
        if (!g_zng_uncompress) return -1;
        unsigned long got = (unsigned long)dlen;
        if (g_zng_uncompress(dst, &got, src, (unsigned long)slen) != Z_OK || got != dlen) return -1;
        return 0;
    }
    /* stock zlib */
    uLongf got = (uLongf)dlen;
    if (uncompress(dst, &got, src, (uLong)slen) != Z_OK || got != dlen) return -1;
    return 0;
}
