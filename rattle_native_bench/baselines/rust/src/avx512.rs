#![allow(dead_code)]

//! Explicit AVX-512 kernels. On stable rustc the `stdarch_x86_avx512` feature is
//! unavailable, so this module forwards to the expert AVX2 kernels. Enable
//! `--features nightly-avx512` on nightly (or RUSTC_BOOTSTRAP=1) for true
//! `_mm512_*` / `vpcompressq` kernels.

#[cfg(not(feature = "nightly-avx512"))]
pub unsafe fn w1(a: &[i64], b: &[i64], out: &mut [i64]) {
    crate::avx2::w1(a, b, out)
}

#[cfg(not(feature = "nightly-avx512"))]
pub unsafe fn w2(a: &[i64], valid: &[u8], lo: i64, hi: i64, out: &mut [i64]) -> usize {
    crate::avx2::w2(a, valid, lo, hi, out)
}

#[cfg(not(feature = "nightly-avx512"))]
pub unsafe fn w3(a: &[i64], b: &[i64], valid: &[u8], thresh: i64, out: &mut [i64]) {
    crate::avx2::w3(a, b, valid, thresh, out)
}

#[cfg(not(feature = "nightly-avx512"))]
pub unsafe fn w4(a: &[i64], valid: &[u8], thresh: i64, acc: &mut [i64; 4]) {
    crate::avx2::w4(a, valid, thresh, acc)
}

#[cfg(not(feature = "nightly-avx512"))]
pub unsafe fn filter_project_page(
    page: &[u8],
    page_rows: usize,
    thresh: i64,
    out: &mut [i64],
    w: usize,
) -> usize {
    crate::avx2::filter_project_page(page, page_rows, thresh, out, w)
}

#[cfg(all(feature = "nightly-avx512", target_arch = "x86_64"))]
use std::arch::x86_64::*;

#[cfg(feature = "nightly-avx512")]
#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn horner8(va: __m512i, vb: __m512i) -> __m512i {
    let three = _mm512_set1_epi64(3);
    let five = _mm512_set1_epi64(5);
    let seven = _mm512_set1_epi64(7);
    let mut t = _mm512_mullo_epi64(va, three);
    t = _mm512_add_epi64(t, five);
    t = _mm512_mullo_epi64(t, va);
    t = _mm512_add_epi64(t, seven);
    t = _mm512_mullo_epi64(t, va);
    _mm512_add_epi64(t, vb)
}

#[cfg(feature = "nightly-avx512")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
pub unsafe fn w1(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const _);
        let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const _);
        _mm512_storeu_si512(out.as_mut_ptr().add(i) as *mut _, horner8(va, vb));
        i += 8;
    }
    while i < n {
        let x = a[i] as u64;
        out[i] = (((x.wrapping_mul(3).wrapping_add(5)).wrapping_mul(x).wrapping_add(7)).wrapping_mul(x)
            .wrapping_add(b[i] as u64)) as i64;
        i += 1;
    }
}

#[cfg(feature = "nightly-avx512")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
pub unsafe fn w2(a: &[i64], valid: &[u8], lo: i64, hi: i64, out: &mut [i64]) -> usize {
    let n = a.len();
    let vlo = _mm512_set1_epi64(lo);
    let vhi = _mm512_set1_epi64(hi);
    let mut w = 0usize;
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const _);
        let m = _mm512_cmpgt_epi64_mask(va, vlo)
            & _mm512_cmplt_epi64_mask(va, vhi)
            & valid[i >> 3] as u8;
        _mm512_mask_compressstoreu_epi64(out.as_mut_ptr().add(w) as *mut _, m, va);
        w += m.count_ones() as usize;
        i += 8;
    }
    while i < n {
        let ai = a[i];
        let keep = ((valid[i >> 3] >> (i & 7)) & 1) != 0 && ai > lo && ai < hi;
        out[w] = ai;
        w += keep as usize;
        i += 1;
    }
    w
}

#[cfg(feature = "nightly-avx512")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
pub unsafe fn w3(a: &[i64], b: &[i64], valid: &[u8], thresh: i64, out: &mut [i64]) {
    let n = a.len();
    let vth = _mm512_set1_epi64(thresh);
    let three = _mm512_set1_epi64(3);
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const _);
        let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const _);
        let m = _mm512_cmpgt_epi64_mask(va, vth) & valid[i >> 3] as u8;
        let proj = _mm512_add_epi64(_mm512_mullo_epi64(va, three), vb);
        _mm512_storeu_si512(out.as_mut_ptr().add(i) as *mut _, _mm512_maskz_mov_epi64(m, proj));
        i += 8;
    }
    while i < n {
        let keep = ((valid[i >> 3] >> (i & 7)) & 1) != 0 && a[i] > thresh;
        let proj = (a[i] as u64).wrapping_mul(3).wrapping_add(b[i] as u64);
        out[i] = (proj & 0u64.wrapping_sub(keep as u64)) as i64;
        i += 1;
    }
}

#[cfg(feature = "nightly-avx512")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
pub unsafe fn w4(a: &[i64], valid: &[u8], thresh: i64, acc: &mut [i64; 4]) {
    let n = a.len();
    let vth = _mm512_set1_epi64(thresh);
    let mut vsum = _mm512_setzero_si512();
    let mut vmin = _mm512_set1_epi64(i64::MAX);
    let mut vmax = _mm512_set1_epi64(i64::MIN);
    let mut count = 0u64;
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const _);
        let m = _mm512_cmpgt_epi64_mask(va, vth) & valid[i >> 3] as u8;
        vsum = _mm512_mask_add_epi64(vsum, m, vsum, va);
        vmin = _mm512_mask_min_epi64(vmin, m, vmin, va);
        vmax = _mm512_mask_max_epi64(vmax, m, vmax, va);
        count += m.count_ones() as u64;
        i += 8;
    }
    let mut sum = _mm512_reduce_add_epi64(vsum) as u64;
    let mut mn = _mm512_reduce_min_epi64(vmin);
    let mut mx = _mm512_reduce_max_epi64(vmax);
    while i < n {
        let ai = a[i];
        if ((valid[i >> 3] >> (i & 7)) & 1) != 0 && ai > thresh {
            sum = sum.wrapping_add(ai as u64);
            count += 1;
            mn = mn.min(ai);
            mx = mx.max(ai);
        }
        i += 1;
    }
    if count == 0 {
        mn = i64::MAX;
        mx = i64::MIN;
    }
    acc[0] = sum as i64;
    acc[1] = mn;
    acc[2] = mx;
    acc[3] = count as i64;
}

#[cfg(feature = "nightly-avx512")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
pub unsafe fn filter_project_page(
    page: &[u8],
    page_rows: usize,
    thresh: i64,
    out: &mut [i64],
    mut w: usize,
) -> usize {
    let a = page.as_ptr() as *const i64;
    let b = page.as_ptr().add(page_rows * 8) as *const i64;
    let valid = page.as_ptr().add(page_rows * 24);
    let vth = _mm512_set1_epi64(thresh);
    let three = _mm512_set1_epi64(3);
    let mut i = 0usize;
    while i + 8 <= page_rows {
        let va = _mm512_loadu_si512(a.add(i) as *const _);
        let m = _mm512_cmpgt_epi64_mask(va, vth) & *valid.add(i >> 3);
        if m != 0 {
            let vb = _mm512_loadu_si512(b.add(i) as *const _);
            let proj = _mm512_add_epi64(_mm512_mullo_epi64(va, three), vb);
            _mm512_mask_compressstoreu_epi64(out.as_mut_ptr().add(w) as *mut _, m, proj);
            w += m.count_ones() as usize;
        }
        i += 8;
    }
    while i < page_rows {
        let ai = *a.add(i);
        if ((*valid.add(i >> 3) >> (i & 7)) & 1) != 0 && ai > thresh {
            out[w] = (ai as u64).wrapping_mul(3).wrapping_add(*b.add(i) as u64) as i64;
            w += 1;
        }
        i += 1;
    }
    w
}
