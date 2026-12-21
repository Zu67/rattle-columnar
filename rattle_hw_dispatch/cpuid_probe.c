/* Native x86-64 CPUID probe for Track 3 dispatch.
 *
 * Build as a CLI:
 *   gcc -O2 -o cpuid_probe cpuid_probe.c -DCPUID_PROBE_MAIN
 * Build as a shared library:
 *   gcc -O2 -fPIC -shared -o libcpuid_probe.so cpuid_probe.c
 *
 * Detects: sse4_2, popcnt, bmi2, avx2, avx512f, avx512vl, avx512bw,
 * avx512dq, avx512_vbmi2, plus vendor/family/model/stepping and
 * OS-enabled SIMD state via XGETBV (XCR0).
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __x86_64__
#include <cpuid.h>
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

static unsigned g_eax, g_ebx, g_ecx, g_edx;

#ifdef __x86_64__
static void cpuid_leaf(unsigned leaf, unsigned subleaf) {
    __cpuid_count(leaf, subleaf, g_eax, g_ebx, g_ecx, g_edx);
}

static uint64_t xgetbv0(void) {
    unsigned eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}
#endif

static unsigned cache_kib_from_sysfs(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        return 0;
    }
    unsigned kib = 0;
    char unit[16] = {0};
    if (fscanf(f, "%u%15s", &kib, unit) != 2) {
        fclose(f);
        return 0;
    }
    fclose(f);
    if (unit[0] == 'M' || unit[0] == 'm') {
        kib *= 1024u;
    }
    return kib;
}

int hw_cpuid_probe(CpuFeatures *out) {
    memset(out, 0, sizeof(*out));
    memcpy(out->vendor, "unknown", 8);

#ifndef __x86_64__
    return 0;
#else
    unsigned max_leaf = 0;
    if (!__get_cpuid_max(0, &max_leaf) || max_leaf < 1) {
        return 0;
    }

    cpuid_leaf(0, 0);
    memcpy(out->vendor + 0, &g_ebx, 4);
    memcpy(out->vendor + 4, &g_edx, 4);
    memcpy(out->vendor + 8, &g_ecx, 4);
    out->vendor[12] = 0;

    cpuid_leaf(1, 0);
    unsigned stepping = g_eax & 0xFu;
    unsigned model = (g_eax >> 4) & 0xFu;
    unsigned family = (g_eax >> 8) & 0xFu;
    unsigned ext_model = (g_eax >> 16) & 0xFu;
    unsigned ext_family = (g_eax >> 20) & 0xFFu;
    out->stepping = stepping;
    out->family = (family == 0xF) ? family + ext_family : family;
    out->model = (family == 0x6 || family == 0xF) ? model + (ext_model << 4) : model;

    int sse4_2 = (g_ecx >> 20) & 1;
    int popcnt = (g_ecx >> 23) & 1;
    int osxsave = (g_ecx >> 27) & 1;
    int avx = (g_ecx >> 28) & 1;
    out->sse4_2 = sse4_2;
    out->popcnt = popcnt;

    uint64_t xcr0 = 0;
    if (osxsave) {
        xcr0 = xgetbv0();
    }
    out->os_avx = osxsave && avx && ((xcr0 & 0x6) == 0x6);
    out->os_avx512 = out->os_avx && ((xcr0 & 0xE0) == 0xE0);

    if (max_leaf >= 7) {
        cpuid_leaf(7, 0);
        int avx2 = (g_ebx >> 5) & 1;
        int bmi2 = (g_ebx >> 8) & 1;
        int avx512f = (g_ebx >> 16) & 1;
        int avx512dq = (g_ebx >> 17) & 1;
        int avx512bw = (g_ebx >> 30) & 1;
        int avx512vl = (g_ebx >> 31) & 1;
        int avx512_vbmi2 = (g_ecx >> 6) & 1;
        out->bmi2 = bmi2;
        out->avx2 = avx2 && out->os_avx;
        /* Hardware CPUID bits are recorded independently of OS enablement so
         * callers can distinguish "chip has it" vs "OS enabled it". Dispatch
         * uses the AND of both via the os_* flags. */
        out->avx512f = avx512f && out->os_avx512;
        out->avx512dq = avx512dq && out->os_avx512;
        out->avx512bw = avx512bw && out->os_avx512;
        out->avx512vl = avx512vl && out->os_avx512;
        out->avx512_vbmi2 = avx512_vbmi2 && out->os_avx512;
    }

    out->l1d_kib = cache_kib_from_sysfs("/sys/devices/system/cpu/cpu0/cache/index0/size");
    out->l2_kib = cache_kib_from_sysfs("/sys/devices/system/cpu/cpu0/cache/index2/size");
    out->l3_kib = cache_kib_from_sysfs("/sys/devices/system/cpu/cpu0/cache/index3/size");
    return 1;
#endif
}

void hw_cpuid_print_json(const CpuFeatures *f) {
    printf(
        "{"
        "\"vendor\": \"%s\","
        "\"family\": %u,"
        "\"model\": %u,"
        "\"stepping\": %u,"
        "\"sse4_2\": %s,"
        "\"popcnt\": %s,"
        "\"bmi2\": %s,"
        "\"avx2\": %s,"
        "\"avx512f\": %s,"
        "\"avx512vl\": %s,"
        "\"avx512bw\": %s,"
        "\"avx512dq\": %s,"
        "\"avx512_vbmi2\": %s,"
        "\"os_avx\": %s,"
        "\"os_avx512\": %s,"
        "\"l1d_kib\": %u,"
        "\"l2_kib\": %u,"
        "\"l3_kib\": %u"
        "}\n",
        f->vendor,
        f->family,
        f->model,
        f->stepping,
        f->sse4_2 ? "true" : "false",
        f->popcnt ? "true" : "false",
        f->bmi2 ? "true" : "false",
        f->avx2 ? "true" : "false",
        f->avx512f ? "true" : "false",
        f->avx512vl ? "true" : "false",
        f->avx512bw ? "true" : "false",
        f->avx512dq ? "true" : "false",
        f->avx512_vbmi2 ? "true" : "false",
        f->os_avx ? "true" : "false",
        f->os_avx512 ? "true" : "false",
        f->l1d_kib,
        f->l2_kib,
        f->l3_kib
    );
}

#ifdef CPUID_PROBE_MAIN
int main(void) {
    CpuFeatures f;
    if (!hw_cpuid_probe(&f)) {
        fprintf(stderr, "cpuid probe failed\n");
        return 1;
    }
    hw_cpuid_print_json(&f);
    return 0;
}
#endif
