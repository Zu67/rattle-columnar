use crate::dataset::{bit_valid, Dataset};
use crate::inflate;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Avx2,
    Avx512,
}

pub fn parse_isa(req: &str) -> Result<Isa, String> {
    match req {
        "scalar" => Ok(Isa::Scalar),
        "avx2" => {
            if is_x86_feature_detected!("avx2") {
                Ok(Isa::Avx2)
            } else {
                Err("AVX2 not available".into())
            }
        }
        "avx512" => {
            if avx512_ok() {
                Ok(Isa::Avx512)
            } else {
                Err("AVX-512 not available".into())
            }
        }
        "auto" => {
            if avx512_ok() {
                Ok(Isa::Avx512)
            } else if is_x86_feature_detected!("avx2") {
                Ok(Isa::Avx2)
            } else {
                Ok(Isa::Scalar)
            }
        }
        other => Err(format!("unknown isa {other}")),
    }
}

fn avx512_ok() -> bool {
    // Explicit `_mm512_*` kernels need rustc nightly (`stdarch_x86_avx512`).
    // Without the feature, `--isa auto` falls through to AVX2; scalar loops
    // still autovectorize to AVX-512 under `RUSTFLAGS=-C target-cpu=native`.
    cfg!(feature = "nightly-avx512")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512bw")
}

/// Pre-allocated output + scratch reused across warmup/trial iterations.
/// Kernel-only timing never allocates or serializes through this struct.
pub struct Scratch {
    pub out_i64: Vec<i64>,
    pub out_u32: Vec<u32>,
    pub w5_tmp: Vec<u32>,
    pub w6_page: Vec<u8>,
    pub count: u64,
    pub extra: u64,
    pub payload_elems: usize,
    pub payload_is_u32: bool,
}

impl Scratch {
    pub fn new(ds: &Dataset) -> Self {
        let pb = ds.page_rows as usize * 24 + ds.page_rows as usize / 8;
        Self {
            out_i64: vec![0; ds.n.max(4)],
            out_u32: vec![0; ds.n],
            w5_tmp: vec![0; ds.n],
            w6_page: vec![0; pb.max(1)],
            count: 0,
            extra: 0,
            payload_elems: 0,
            payload_is_u32: false,
        }
    }

    pub fn payload_bytes(&self) -> &[u8] {
        if self.payload_is_u32 {
            let n = self.payload_elems;
            unsafe { std::slice::from_raw_parts(self.out_u32.as_ptr() as *const u8, n * 4) }
        } else {
            let n = self.payload_elems;
            unsafe { std::slice::from_raw_parts(self.out_i64.as_ptr() as *const u8, n * 8) }
        }
    }
}

#[inline]
fn horner(a: i64, b: i64) -> i64 {
    let x = a as u64;
    (((x.wrapping_mul(3).wrapping_add(5)).wrapping_mul(x).wrapping_add(7)).wrapping_mul(x)
        .wrapping_add(b as u64)) as i64
}

pub fn run(workload: &str, ds: &Dataset, isa: Isa, inflater: &str, scratch: &mut Scratch) -> Result<(), String> {
    match workload {
        "W1_numerical" => Ok(w1(ds, isa, scratch)),
        "W2_filter" => Ok(w2(ds, isa, scratch)),
        "W3_cond_arith" => Ok(w3(ds, isa, scratch)),
        "W4_reduction" => Ok(w4(ds, isa, scratch)),
        "W5_bitmanip" => Ok(w5(ds, scratch)),
        "W6_compressed" => w6(ds, isa, inflater, scratch),
        other => Err(format!("unknown workload {other}")),
    }
}

fn w1(ds: &Dataset, isa: Isa, scratch: &mut Scratch) {
    let n = ds.n;
    let out = &mut scratch.out_i64[..n];
    match isa {
        Isa::Avx512 if avx512_ok() => unsafe { crate::avx512::w1(&ds.a, &ds.b, out) },
        Isa::Avx2 if is_x86_feature_detected!("avx2") => unsafe { crate::avx2::w1(&ds.a, &ds.b, out) },
        _ => {
            for i in 0..n {
                out[i] = horner(ds.a[i], ds.b[i]);
            }
        }
    }
    scratch.count = n as u64;
    scratch.extra = 0;
    scratch.payload_elems = n;
    scratch.payload_is_u32 = false;
}

fn w2(ds: &Dataset, isa: Isa, scratch: &mut Scratch) {
    let out = &mut scratch.out_i64[..ds.n];
    let w = match isa {
        Isa::Avx512 if avx512_ok() => unsafe { crate::avx512::w2(&ds.a, &ds.valid, ds.lo, ds.hi, out) },
        Isa::Avx2 if is_x86_feature_detected!("avx2") => unsafe {
            crate::avx2::w2(&ds.a, &ds.valid, ds.lo, ds.hi, out)
        },
        _ => {
            let mut w = 0usize;
            for i in 0..ds.n {
                let ai = ds.a[i];
                let keep = bit_valid(&ds.valid, i) & (ai > ds.lo) & (ai < ds.hi);
                out[w] = ai;
                w += keep as usize;
            }
            w
        }
    };
    scratch.count = w as u64;
    scratch.extra = 0;
    scratch.payload_elems = w;
    scratch.payload_is_u32 = false;
}

fn w3(ds: &Dataset, isa: Isa, scratch: &mut Scratch) {
    let out = &mut scratch.out_i64[..ds.n];
    match isa {
        Isa::Avx512 if avx512_ok() => unsafe { crate::avx512::w3(&ds.a, &ds.b, &ds.valid, ds.thresh, out) },
        Isa::Avx2 if is_x86_feature_detected!("avx2") => unsafe {
            crate::avx2::w3(&ds.a, &ds.b, &ds.valid, ds.thresh, out)
        },
        _ => {
            for i in 0..ds.n {
                let keep = bit_valid(&ds.valid, i) & (ds.a[i] > ds.thresh);
                let proj = (ds.a[i] as u64).wrapping_mul(3).wrapping_add(ds.b[i] as u64);
                out[i] = (proj & (0u64.wrapping_sub(keep as u64))) as i64;
            }
        }
    }
    scratch.count = ds.n as u64;
    scratch.extra = 0;
    scratch.payload_elems = ds.n;
    scratch.payload_is_u32 = false;
}

fn w4(ds: &Dataset, isa: Isa, scratch: &mut Scratch) {
    let acc = &mut scratch.out_i64[..4];
    let mut tmp = [0i64; 4];
    match isa {
        Isa::Avx512 if avx512_ok() => unsafe { crate::avx512::w4(&ds.a, &ds.valid, ds.thresh, &mut tmp) },
        Isa::Avx2 if is_x86_feature_detected!("avx2") => unsafe {
            crate::avx2::w4(&ds.a, &ds.valid, ds.thresh, &mut tmp)
        },
        _ => {
            let mut sum = 0u64;
            let mut count = 0u64;
            let mut mn = i64::MAX;
            let mut mx = i64::MIN;
            for i in 0..ds.n {
                let ai = ds.a[i];
                let keep = bit_valid(&ds.valid, i) & (ai > ds.thresh);
                let mask = 0u64.wrapping_sub(keep as u64);
                sum = sum.wrapping_add((ai as u64) & mask);
                count += keep as u64;
                if keep {
                    mn = mn.min(ai);
                    mx = mx.max(ai);
                }
            }
            if count == 0 {
                mn = i64::MAX;
                mx = i64::MIN;
            }
            tmp = [sum as i64, mn, mx, count as i64];
        }
    }
    acc.copy_from_slice(&tmp);
    scratch.count = 4;
    scratch.extra = 0;
    scratch.payload_elems = 4;
    scratch.payload_is_u32 = false;
}

fn unpack_u10(packed: &[u8], n: usize, out: &mut [u32]) {
    let groups = n / 4;
    for g in 0..groups {
        let bi = g * 5;
        let vi = g * 4;
        let b0 = packed[bi] as u32;
        let b1 = packed[bi + 1] as u32;
        let b2 = packed[bi + 2] as u32;
        let b3 = packed[bi + 3] as u32;
        let b4 = packed[bi + 4] as u32;
        out[vi] = b0 | ((b1 & 0x03) << 8);
        out[vi + 1] = (b1 >> 2) | ((b2 & 0x0F) << 6);
        out[vi + 2] = (b2 >> 4) | ((b3 & 0x3F) << 4);
        out[vi + 3] = (b3 >> 6) | (b4 << 2);
    }
}

fn w5(ds: &Dataset, scratch: &mut Scratch) {
    let n = ds.n;
    let nbytes = (n + 7) / 8;
    let mut pop = 0u64;
    let mut i = 0usize;
    while i + 8 <= nbytes {
        let mut w = [0u8; 8];
        w.copy_from_slice(&ds.valid[i..i + 8]);
        pop += u64::from_le_bytes(w).count_ones() as u64;
        i += 8;
    }
    while i < nbytes {
        pop += ds.valid[i].count_ones() as u64;
        i += 1;
    }
    let spare = nbytes * 8 - n;
    if spare > 0 {
        let last = ds.valid[nbytes - 1];
        let mask = ((1u32 << (8 - spare)) - 1) as u8;
        pop -= (last & !mask).count_ones() as u64;
    }
    unpack_u10(&ds.packed, n, &mut scratch.w5_tmp[..n]);
    let mut w = 0usize;
    for r in 0..n {
        if bit_valid(&ds.valid, r) {
            scratch.out_u32[w] = scratch.w5_tmp[r];
            w += 1;
        }
    }
    scratch.count = w as u64;
    scratch.extra = pop;
    scratch.payload_elems = w;
    scratch.payload_is_u32 = true;
}

fn w6(ds: &Dataset, isa: Isa, inflater: &str, scratch: &mut Scratch) -> Result<(), String> {
    if inflater != "auto" && !inflate::has(inflater) {
        return Err(format!("inflater {inflater} not available"));
    }
    let inflater = if inflater == "auto" {
        inflate::auto_name()
    } else {
        inflater
    };
    let page_rows = ds.page_rows as usize;
    let mut pos = 0usize;
    let mut w = 0usize;
    let stream = &ds.zlib;
    for _ in 0..ds.n_pages {
        if pos + 4 > stream.len() {
            break;
        }
        let clen = u32::from_le_bytes(stream[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + clen > stream.len() {
            break;
        }
        inflate::inflate_page(inflater, &stream[pos..pos + clen], &mut scratch.w6_page)
            .map_err(|_| "inflate failed".to_string())?;
        pos += clen;
        w = filter_project_page(&scratch.w6_page, page_rows, ds.thresh, &mut scratch.out_i64, w, isa);
    }
    scratch.count = w as u64;
    scratch.extra = 0;
    scratch.payload_elems = w;
    scratch.payload_is_u32 = false;
    Ok(())
}

fn filter_project_page(
    page: &[u8],
    page_rows: usize,
    thresh: i64,
    out: &mut [i64],
    mut w: usize,
    isa: Isa,
) -> usize {
    let a_bytes = &page[..page_rows * 8];
    let b_off = page_rows * 8;
    let v_off = page_rows * 24;
    match isa {
        Isa::Avx512 if avx512_ok() => unsafe {
            crate::avx512::filter_project_page(page, page_rows, thresh, out, w)
        }
        Isa::Avx2 if is_x86_feature_detected!("avx2") => unsafe {
            crate::avx2::filter_project_page(page, page_rows, thresh, out, w)
        }
        _ => {
            for i in 0..page_rows {
                let off = i * 8;
                let ai = i64::from_le_bytes(a_bytes[off..off + 8].try_into().unwrap());
                let keep = ((page[v_off + (i >> 3)] >> (i & 7)) & 1) != 0 && ai > thresh;
                let bi = i64::from_le_bytes(page[b_off + off..b_off + off + 8].try_into().unwrap());
                out[w] = (ai as u64).wrapping_mul(3).wrapping_add(bi as u64) as i64;
                w += keep as usize;
            }
            w
        }
    }
}
