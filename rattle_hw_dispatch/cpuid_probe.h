/* Shared CPUID+XGETBV probe ABI. Linked into libkernels_*.so and the bench. */
#ifndef RATTLE_HW_DISPATCH_CPUID_PROBE_H
#define RATTLE_HW_DISPATCH_CPUID_PROBE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CpuFeatures {
    char vendor[13];
    unsigned family;
    unsigned model;
    unsigned stepping;
    int sse4_2;
    int popcnt;
    int bmi2;
    int avx2;
    int avx512f;
    int avx512vl;
    int avx512bw;
    int avx512dq;
    int avx512_vbmi2;
    int os_avx;        /* XCR0 XMM+YMM */
    int os_avx512;     /* XCR0 opmask+ZMM_hi256+ZMM_hi16 */
    unsigned l1d_kib;
    unsigned l2_kib;
    unsigned l3_kib;
} CpuFeatures;

int hw_cpuid_probe(CpuFeatures *out);
void hw_cpuid_print_json(const CpuFeatures *f);

#ifdef __cplusplus
}
#endif

#endif /* RATTLE_HW_DISPATCH_CPUID_PROBE_H */
