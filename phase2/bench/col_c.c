// Native C (-O3 -march=native) baselines for all columnar primitives + 5-tier B1 (scalar) and B2 (AVX-512 intrinsics).
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <immintrin.h>

size_t c_bitmap_and(const uint8_t* a, size_t n, const uint8_t* b, uint8_t* out) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] & b[i];
    return n;
}

size_t c_bitmap_popcount(const uint8_t* bm, size_t n_bits) {
    size_t full_bytes = n_bits >> 3;
    size_t rem_bits = n_bits & 7;
    size_t count = 0;
    size_t i = 0;
    for (; i + 8 <= full_bytes; i += 8) {
        uint64_t w;
        memcpy(&w, bm + i, 8);
        count += (size_t)__builtin_popcountll(w);
    }
    for (; i < full_bytes; i++) count += (size_t)__builtin_popcount((unsigned)bm[i]);
    if (rem_bits > 0) {
        uint8_t mask = (uint8_t)((1u << rem_bits) - 1u);
        count += (size_t)__builtin_popcount((unsigned)(bm[full_bytes] & mask));
    }
    return count;
}

size_t c_cmp_gt_i64_bitmap(const int64_t* a, size_t n, int64_t thresh, uint8_t* out) {
    size_t full_bytes = n >> 3;
    for (size_t b = 0; b < full_bytes; b++) {
        size_t base = b << 3;
        uint8_t m = 0;
        if (a[base] > thresh) m |= 1;
        if (a[base+1] > thresh) m |= 2;
        if (a[base+2] > thresh) m |= 4;
        if (a[base+3] > thresh) m |= 8;
        if (a[base+4] > thresh) m |= 16;
        if (a[base+5] > thresh) m |= 32;
        if (a[base+6] > thresh) m |= 64;
        if (a[base+7] > thresh) m |= 128;
        out[b] = m;
    }
    size_t rem = n & 7;
    if (rem > 0) {
        size_t base = full_bytes << 3;
        uint8_t m = 0;
        for (size_t k = 0; k < rem; k++) if (a[base+k] > thresh) m |= (uint8_t)(1u << k);
        out[full_bytes] = m;
    }
    return n;
}

size_t c_mul3_add_i64(const int64_t* a, const int64_t* b, size_t n, int64_t* out) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] * 3 + b[i];
    return n;
}

size_t c_filter_gt_to_sel(const int64_t* a, size_t n, int64_t thresh, uint32_t* sel) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        if (a[i] > thresh) sel[w++] = (uint32_t)i;
    }
    return w;
}

size_t c_take_i64(const int64_t* src, size_t src_len, const uint32_t* sel, size_t n, int64_t* out) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        size_t idx = sel[i];
        if (idx < src_len) out[w++] = src[idx];
    }
    return w;
}

size_t c_filter_by_bitmap_i64(const int64_t* src, size_t n, const uint8_t* bm, int64_t* out) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        if ((bm[i >> 3] >> (i & 7)) & 1) out[w++] = src[i];
    }
    return w;
}

size_t c_case_when_i64(
    const uint8_t* cond_bm, size_t n_bytes,
    const int64_t* x, const uint8_t* xv,
    const int64_t* y, const uint8_t* yv,
    size_t n, int64_t* out, uint8_t* out_v
) {
    for (size_t b = 0; b < n_bytes; b++) {
        uint8_t cm = cond_bm[b];
        out_v[b] = (cm & xv[b]) | ((uint8_t)(~cm) & yv[b]);
    }
    for (size_t i = 0; i < n; i++) {
        int take_x = (cond_bm[i >> 3] >> (i & 7)) & 1;
        out[i] = take_x ? x[i] : y[i];
    }
    return n;
}

size_t c_utf8_prefix_match_count(const int32_t* offsets, size_t n_off, const uint8_t* data, size_t data_len, const uint8_t* prefix, size_t plen) {
    size_t n = n_off - 1;
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t s = offsets[i], e = offsets[i+1];
        if (s >= 0 && e >= s && (size_t)e <= data_len && (size_t)(e - s) >= plen) {
            if (memcmp(data + s, prefix, plen) == 0) count++;
        }
    }
    return count;
}

size_t c_utf8_byte_scan_count(const uint8_t* data, size_t n, uint8_t target) {
    size_t count = 0;
    for (size_t i = 0; i < n; i++) if (data[i] == target) count++;
    return count;
}

size_t c_pack_u10(const uint32_t* vals, size_t n, uint8_t* out) {
    size_t groups = n >> 2;
    for (size_t g = 0; g < groups; g++) {
        size_t vi = g << 2, bi = g * 5;
        uint32_t v0 = vals[vi] & 0x3FF, v1 = vals[vi+1] & 0x3FF, v2 = vals[vi+2] & 0x3FF, v3 = vals[vi+3] & 0x3FF;
        out[bi]   = (uint8_t)(v0 & 0xFF);
        out[bi+1] = (uint8_t)(((v0 >> 8) & 0x03) | ((v1 & 0x3F) << 2));
        out[bi+2] = (uint8_t)(((v1 >> 6) & 0x0F) | ((v2 & 0x0F) << 4));
        out[bi+3] = (uint8_t)(((v2 >> 4) & 0x3F) | ((v3 & 0x03) << 6));
        out[bi+4] = (uint8_t)((v3 >> 2) & 0xFF);
    }
    return groups * 5;
}

size_t c_unpack_u10(const uint8_t* packed, size_t n, uint32_t* out) {
    size_t groups = n >> 2;
    for (size_t g = 0; g < groups; g++) {
        size_t bi = g * 5, vi = g << 2;
        uint32_t b0 = packed[bi], b1 = packed[bi+1], b2 = packed[bi+2], b3 = packed[bi+3], b4 = packed[bi+4];
        out[vi]   = b0 | ((b1 & 0x03) << 8);
        out[vi+1] = (b1 >> 2) | ((b2 & 0x0F) << 6);
        out[vi+2] = (b2 >> 4) | ((b3 & 0x3F) << 4);
        out[vi+3] = (b3 >> 6) | (b4 << 2);
    }
    return n;
}

size_t c_dict_decode_i32_i64(const int32_t* codes, size_t n, const int64_t* dict, size_t dlen, int64_t* out) {
    size_t ok = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t c = codes[i];
        if (c >= 0 && (size_t)c < dlen) { out[i] = dict[c]; ok++; }
        else out[i] = 0;
    }
    return ok;
}

size_t c_rle_decode_i64(const int64_t* vals, const uint32_t* runs, size_t n_runs, int64_t* out, size_t cap) {
    size_t pos = 0;
    for (size_t r = 0; r < n_runs; r++) {
        int64_t v = vals[r];
        size_t rem = runs[r];
        if (rem > cap - pos) rem = cap - pos;
        for (size_t k = 0; k < rem; k++) out[pos++] = v;
    }
    return pos;
}

// B1: C scalar auto-vectorized fused filter + project
size_t c_fused_scalar(const int64_t* __restrict__ a, const int64_t* __restrict__ b,
                      const int64_t* __restrict__ c, const uint8_t* __restrict__ b_valid,
                      int64_t* __restrict__ out, size_t n) {
    size_t written = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t ai = a[i];
        int64_t ci = c[i];
        if (ai > 100 && ci < 500) {
            if ((b_valid[i >> 3] >> (i & 7)) & 1) {
                out[written++] = (int64_t)((uint64_t)ai * 3ULL + (uint64_t)b[i]);
            }
        }
    }
    return written;
}

// B2: C explicit AVX-512 intrinsics fused filter + project (vpcompressq + mask compressstore)
size_t c_fused_avx512(const int64_t* __restrict__ a, const int64_t* __restrict__ b,
                      const int64_t* __restrict__ c, const uint8_t* __restrict__ b_valid,
                      int64_t* __restrict__ out, size_t n) {
    size_t written = 0;
    size_t i = 0;
    const __m512i v100 = _mm512_set1_epi64(100);
    const __m512i v500 = _mm512_set1_epi64(500);
    for (; i + 8 <= n; i += 8) {
        __m512i va = _mm512_loadu_si512((const void*)(a + i));
        __m512i vc = _mm512_loadu_si512((const void*)(c + i));
        __mmask8 ma = _mm512_cmpgt_epi64_mask(va, v100);
        __mmask8 mc = _mm512_cmplt_epi64_mask(vc, v500);
        __mmask8 mv = (__mmask8)b_valid[i >> 3];
        __mmask8 m = ma & mc & mv;
        if (m) {
            __m512i vb = _mm512_loadu_si512((const void*)(b + i));
            __m512i v3a = _mm512_add_epi64(_mm512_slli_epi64(va, 1), va);
            __m512i vres = _mm512_add_epi64(v3a, vb);
            _mm512_mask_compressstoreu_epi64((void*)(out + written), m, vres);
            written += (size_t)__builtin_popcount((unsigned)m);
        }
    }
    for (; i < n; i++) {
        int64_t ai = a[i], ci = c[i];
        if (ai > 100 && ci < 500 && ((b_valid[i >> 3] >> (i & 7)) & 1)) {
            out[written++] = (int64_t)((uint64_t)ai * 3ULL + (uint64_t)b[i]);
        }
    }
    return written;
}
