/* Name table + CPUID-gated hw_kernel_supported.
 * Compile: -O3 -fPIC -fno-lto   (NO -mavx*)
 */
#include "kernels.h"
#include "../cpuid_probe.h"

#include <string.h>

static const char *const k_names[] = {
    "scalar_ref",
    "scalar_bounds_checked",
    "scalar_bounds_elim",
    "branchless",
    "fused_unroll2",
    "fused_unroll4",
    "aligned_tiled",
    "unaligned_untiled",
    "avx2",
    "avx512f",
    "avx512vl_bw_dq",
    "avx512_vbmi2",
    NULL
};

const char *const *hw_kernel_names(void) {
    return k_names;
}

kernel_fn hw_kernel_lookup(const char *name) {
    if (name == NULL) {
        return NULL;
    }
    if (strcmp(name, "scalar_ref") == 0) return hw_scalar_ref;
    if (strcmp(name, "scalar_bounds_checked") == 0) return hw_scalar_bounds_checked_n;
    if (strcmp(name, "scalar_bounds_elim") == 0) return hw_scalar_bounds_elim;
    if (strcmp(name, "branchless") == 0) return hw_branchless;
    if (strcmp(name, "fused_unroll2") == 0) return hw_fused_unroll2;
    if (strcmp(name, "fused_unroll4") == 0) return hw_fused_unroll4;
    if (strcmp(name, "aligned_tiled") == 0) return hw_aligned_tiled;
    if (strcmp(name, "unaligned_untiled") == 0) return hw_unaligned_untiled;
    if (strcmp(name, "avx2") == 0) return hw_avx2;
    if (strcmp(name, "avx512f") == 0) return hw_avx512f;
    if (strcmp(name, "avx512vl_bw_dq") == 0) return hw_avx512vl_bw_dq;
    if (strcmp(name, "avx512_vbmi2") == 0) return hw_avx512_vbmi2;
    return NULL;
}

static int is_scalar_name(const char *name) {
    return strcmp(name, "scalar_ref") == 0
        || strcmp(name, "scalar_bounds_checked") == 0
        || strcmp(name, "scalar_bounds_elim") == 0
        || strcmp(name, "branchless") == 0
        || strcmp(name, "fused_unroll2") == 0
        || strcmp(name, "fused_unroll4") == 0
        || strcmp(name, "aligned_tiled") == 0
        || strcmp(name, "unaligned_untiled") == 0;
}

int hw_kernel_supported(const char *name) {
    if (name == NULL || hw_kernel_lookup(name) == NULL) {
        return 0;
    }
    if (is_scalar_name(name)) {
        return 1;
    }
    CpuFeatures f;
    if (!hw_cpuid_probe(&f)) {
        return 0;
    }
    /* hw_cpuid_probe already ANDs ISA bits with XCR0 OS enablement. */
    if (strcmp(name, "avx2") == 0) {
        return f.avx2 && f.os_avx;
    }
    if (strcmp(name, "avx512f") == 0) {
        return f.avx512f && f.os_avx512;
    }
    if (strcmp(name, "avx512vl_bw_dq") == 0) {
        return f.avx512f && f.avx512vl && f.avx512bw && f.avx512dq && f.os_avx512;
    }
    if (strcmp(name, "avx512_vbmi2") == 0) {
        return f.avx512f && f.avx512vl && f.avx512bw && f.avx512dq
            && f.avx512_vbmi2 && f.os_avx512;
    }
    return 0;
}
