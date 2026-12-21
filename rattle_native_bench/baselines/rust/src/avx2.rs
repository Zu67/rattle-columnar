#![allow(dead_code)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mullo_epi64(a: __m256i, b: __m256i) -> __m256i {
    let ll = _mm256_mul_epu32(a, b);
    let ah = _mm256_srli_epi64(a, 32);
    let bh = _mm256_srli_epi64(b, 32);
    let lh = _mm256_mul_epu32(a, bh);
    let hl = _mm256_mul_epu32(ah, b);
    let cross = _mm256_slli_epi64(_mm256_add_epi64(lh, hl), 32);
    _mm256_add_epi64(ll, cross)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn horner4(va: __m256i, vb: __m256i) -> __m256i {
    let three = _mm256_set1_epi64x(3);
    let five = _mm256_set1_epi64x(5);
    let seven = _mm256_set1_epi64x(7);
    let mut t = mullo_epi64(va, three);
    t = _mm256_add_epi64(t, five);
    t = mullo_epi64(t, va);
    t = _mm256_add_epi64(t, seven);
    t = mullo_epi64(t, va);
    _mm256_add_epi64(t, vb)
}

#[target_feature(enable = "avx2")]
pub unsafe fn w1(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, horner4(va, vb));
        i += 4;
    }
    while i < n {
        let x = a[i] as u64;
        out[i] = (((x.wrapping_mul(3).wrapping_add(5)).wrapping_mul(x).wrapping_add(7)).wrapping_mul(x)
            .wrapping_add(b[i] as u64)) as i64;
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn w2(a: &[i64], valid: &[u8], lo: i64, hi: i64, out: &mut [i64]) -> usize {
    let n = a.len();
    let vlo = _mm256_set1_epi64x(lo);
    let vhi = _mm256_set1_epi64x(hi);
    let mut w = 0usize;
    let mut i = 0usize;
    while i + 8 <= n {
        let a0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let a1 = _mm256_loadu_si256(a.as_ptr().add(i + 4) as *const __m256i);
        let m0 = _mm256_and_si256(_mm256_cmpgt_epi64(a0, vlo), _mm256_cmpgt_epi64(vhi, a0));
        let m1 = _mm256_and_si256(_mm256_cmpgt_epi64(a1, vlo), _mm256_cmpgt_epi64(vhi, a1));
        let lo_m = _mm256_movemask_pd(_mm256_castsi256_pd(m0)) as u32;
        let hi_m = _mm256_movemask_pd(_mm256_castsi256_pd(m1)) as u32;
        let mut mask = (lo_m | (hi_m << 4)) & valid[i >> 3] as u32;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            out[w] = *a.get_unchecked(i + bit);
            w += 1;
            mask &= mask - 1;
        }
        i += 8;
    }
    while i < n {
        let ai = a[i];
        if ((valid[i >> 3] >> (i & 7)) & 1) != 0 && ai > lo && ai < hi {
            out[w] = ai;
            w += 1;
        }
        i += 1;
    }
    w
}

#[target_feature(enable = "avx2")]
pub unsafe fn w3(a: &[i64], b: &[i64], valid: &[u8], thresh: i64, out: &mut [i64]) {
    let n = a.len();
    let vth = _mm256_set1_epi64x(thresh);
    let three = _mm256_set1_epi64x(3);
    let mut i = 0usize;
    while i + 8 <= n {
        let vb = valid[i >> 3] as u32;
        for pass in 0..2 {
            let base = i + pass * 4;
            let va = _mm256_loadu_si256(a.as_ptr().add(base) as *const __m256i);
            let vbv = _mm256_loadu_si256(b.as_ptr().add(base) as *const __m256i);
            let gt = _mm256_cmpgt_epi64(va, vth);
            let mut m = _mm256_movemask_pd(_mm256_castsi256_pd(gt)) as u32;
            m &= (vb >> (pass * 4)) & 0xF;
            let k = _mm256_set_epi64x(
                if m & 8 != 0 { -1 } else { 0 },
                if m & 4 != 0 { -1 } else { 0 },
                if m & 2 != 0 { -1 } else { 0 },
                if m & 1 != 0 { -1 } else { 0 },
            );
            let proj = _mm256_add_epi64(mullo_epi64(va, three), vbv);
            _mm256_storeu_si256(out.as_mut_ptr().add(base) as *mut __m256i, _mm256_and_si256(proj, k));
        }
        i += 8;
    }
    while i < n {
        let keep = (((valid[i >> 3] >> (i & 7)) & 1) != 0) && a[i] > thresh;
        let proj = (a[i] as u64).wrapping_mul(3).wrapping_add(b[i] as u64);
        out[i] = (proj & 0u64.wrapping_sub(keep as u64)) as i64;
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn min64(a: __m256i, b: __m256i) -> __m256i {
    _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(a, b))
}
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn max64(a: __m256i, b: __m256i) -> __m256i {
    _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b))
}

#[target_feature(enable = "avx2")]
pub unsafe fn w4(a: &[i64], valid: &[u8], thresh: i64, acc: &mut [i64; 4]) {
    let n = a.len();
    let vth = _mm256_set1_epi64x(thresh);
    let mut vsum = _mm256_setzero_si256();
    let mut vmin = _mm256_set1_epi64x(i64::MAX);
    let mut vmax = _mm256_set1_epi64x(i64::MIN);
    let mut count = 0u64;
    let mut i = 0usize;
    while i + 4 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let gt = _mm256_cmpgt_epi64(va, vth);
        let mut m = _mm256_movemask_pd(_mm256_castsi256_pd(gt)) as u32;
        let mut vbits = 0u32;
        for k in 0..4 {
            vbits |= (((valid[(i + k) >> 3] >> ((i + k) & 7)) & 1) as u32) << k;
        }
        m &= vbits;
        count += m.count_ones() as u64;
        let k = _mm256_set_epi64x(
            if m & 8 != 0 { -1 } else { 0 },
            if m & 4 != 0 { -1 } else { 0 },
            if m & 2 != 0 { -1 } else { 0 },
            if m & 1 != 0 { -1 } else { 0 },
        );
        vsum = _mm256_add_epi64(vsum, _mm256_and_si256(va, k));
        vmin = _mm256_blendv_epi8(vmin, min64(vmin, va), k);
        vmax = _mm256_blendv_epi8(vmax, max64(vmax, va), k);
        i += 4;
    }
    let mut tmp_sum = [0i64; 4];
    let mut tmp_min = [0i64; 4];
    let mut tmp_max = [0i64; 4];
    _mm256_storeu_si256(tmp_sum.as_mut_ptr() as *mut __m256i, vsum);
    _mm256_storeu_si256(tmp_min.as_mut_ptr() as *mut __m256i, vmin);
    _mm256_storeu_si256(tmp_max.as_mut_ptr() as *mut __m256i, vmax);
    let mut sum = tmp_sum.iter().fold(0u64, |s, x| s.wrapping_add(*x as u64));
    let mut mn = tmp_min[0];
    let mut mx = tmp_max[0];
    for k in 1..4 {
        mn = mn.min(tmp_min[k]);
        mx = mx.max(tmp_max[k]);
    }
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

#[target_feature(enable = "avx2")]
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
    let vth = _mm256_set1_epi64x(thresh);
    let three = _mm256_set1_epi64x(3);
    let mut i = 0usize;
    while i + 8 <= page_rows {
        let vb = *valid.add(i >> 3) as u32;
        let a0 = _mm256_loadu_si256(a.add(i) as *const __m256i);
        let a1 = _mm256_loadu_si256(a.add(i + 4) as *const __m256i);
        let b0 = _mm256_loadu_si256(b.add(i) as *const __m256i);
        let b1 = _mm256_loadu_si256(b.add(i + 4) as *const __m256i);
        let m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(a0, vth))) as u32;
        let m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(a1, vth))) as u32;
        let mut mask = (m0 | (m1 << 4)) & vb;
        let p0 = _mm256_add_epi64(mullo_epi64(a0, three), b0);
        let p1 = _mm256_add_epi64(mullo_epi64(a1, three), b1);
        let mut tmp = [0i64; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, p0);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(4) as *mut __m256i, p1);
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            out[w] = tmp[bit];
            w += 1;
            mask &= mask - 1;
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
