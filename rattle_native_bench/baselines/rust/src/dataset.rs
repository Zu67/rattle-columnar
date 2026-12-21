use std::fs;
use std::path::Path;

pub const HEADER_SIZE: usize = 128;

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Dataset {
    pub n: usize,
    pub lo: i64,
    pub hi: i64,
    pub thresh: i64,
    pub n_pages: u32,
    pub page_rows: u32,
    pub a: Vec<i64>,
    pub b: Vec<i64>,
    pub c: Vec<i64>, // retained so W6 pages stay bitwise-identical to the C layout
    pub valid: Vec<u8>,
    pub packed: Vec<u8>,
    pub zlib: Vec<u8>,
}

fn load_i64_slice(buf: &[u8], off: usize, n: usize) -> Vec<i64> {
    let bytes = &buf[off..off + n * 8];
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn load(path: &Path) -> Result<Dataset, String> {
    let buf = fs::read(path).map_err(|e| e.to_string())?;
    if buf.len() < HEADER_SIZE {
        return Err("truncated header".into());
    }
    let magic = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    if magic != 0x424E5452 {
        return Err(format!("bad magic {magic:#x}"));
    }
    let n = u64::from_le_bytes(buf[8..16].try_into().unwrap()) as usize;
    let lo = i64::from_le_bytes(buf[16..24].try_into().unwrap());
    let hi = i64::from_le_bytes(buf[24..32].try_into().unwrap());
    let thresh = i64::from_le_bytes(buf[32..40].try_into().unwrap());
    let n_pages = u32::from_le_bytes(buf[48..52].try_into().unwrap());
    let page_rows = u32::from_le_bytes(buf[52..56].try_into().unwrap());
    let packed_off = u64::from_le_bytes(buf[56..64].try_into().unwrap()) as usize;
    let zlib_off = u64::from_le_bytes(buf[64..72].try_into().unwrap()) as usize;
    let zlib_len = u64::from_le_bytes(buf[72..80].try_into().unwrap()) as usize;
    let off_a = HEADER_SIZE;
    let off_b = off_a + n * 8;
    let off_c = off_b + n * 8;
    let off_v = off_c + n * 8;
    let vlen = (n + 7) / 8;
    let plen = (n / 4) * 5;
    Ok(Dataset {
        n,
        lo,
        hi,
        thresh,
        n_pages,
        page_rows,
        a: load_i64_slice(&buf, off_a, n),
        b: load_i64_slice(&buf, off_b, n),
        c: load_i64_slice(&buf, off_c, n),
        valid: buf[off_v..off_v + vlen].to_vec(),
        packed: buf[packed_off..packed_off + plen].to_vec(),
        zlib: buf[zlib_off..zlib_off + zlib_len].to_vec(),
    })
}

#[inline]
pub fn bit_valid(bm: &[u8], i: usize) -> bool {
    ((bm[i >> 3] >> (i & 7)) & 1) != 0
}
