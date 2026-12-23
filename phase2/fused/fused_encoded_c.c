#include <stdint.h>
#include <stddef.h>

static inline uint32_t c_get_u10(const uint8_t* p, size_t idx) {
    size_t g = idx >> 2, lane = idx & 3, bi = g * 5;
    if (lane == 0) return (uint32_t)p[bi] | (((uint32_t)p[bi+1] & 0x03u) << 8);
    if (lane == 1) return ((uint32_t)p[bi+1] >> 2) | (((uint32_t)p[bi+2] & 0x0Fu) << 6);
    if (lane == 2) return ((uint32_t)p[bi+2] >> 4) | (((uint32_t)p[bi+3] & 0x3Fu) << 4);
    return ((uint32_t)p[bi+3] >> 6) | ((uint32_t)p[bi+4] << 2);
}

size_t c_fused_encoded_query(
    const int64_t* __restrict__ c_vals, const uint32_t* __restrict__ c_runs, size_t n_runs,
    const uint8_t* __restrict__ a_packed, int64_t a_base,
    const int32_t* __restrict__ b_codes, const int64_t* __restrict__ b_dict, size_t dlen,
    const uint8_t* __restrict__ b_valid,
    int64_t* __restrict__ out, size_t n
) {
    size_t row = 0, written = 0;
    for (size_t r = 0; r < n_runs && row < n; r++) {
        int64_t cv = c_vals[r];
        size_t step = c_runs[r];
        if (step > n - row) step = n - row;
        if (cv < 500) {
            size_t end_row = row + step;
            for (size_t i = row; i < end_row; i++) {
                if ((b_valid[i >> 3] >> (i & 7)) & 1) {
                    int64_t av = a_base + (int64_t)c_get_u10(a_packed, i);
                    if (av > 100) {
                        int32_t code = b_codes[i];
                        if (code >= 0 && (size_t)code < dlen) {
                            out[written++] = av * 3 + b_dict[code];
                        }
                    }
                }
            }
        }
        row += step;
    }
    return written;
}
