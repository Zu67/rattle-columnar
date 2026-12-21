//! Optimized Rust baseline with identical Track 6 semantics (see common.py).
//! Compiled: rustc -C opt-level=3 -C target-cpu=native
//! UNVERIFIED orchestration: std::thread. Inner loop is safe-Rust scalar (no asm).

use std::env;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

const GOLDEN: u64 = 0x9E3779B97F4A7C15;
const C1: u64 = 0xBF58476D1CE4E5B9;
const C2: u64 = 0x94D049BB133111EB;
static SINK: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(C1);
    z = (z ^ (z >> 27)).wrapping_mul(C2);
    z ^ (z >> 31)
}

#[inline(always)]
fn lane_u64(row: u64, lane: u32) -> u64 {
    splitmix64_mix(row.wrapping_mul(4).wrapping_add(lane as u64).wrapping_add(GOLDEN))
}

#[inline(always)]
fn wrap_proj(a: i64, b: i64) -> i64 {
    (a as u64).wrapping_mul(3).wrapping_add(b as u64) as i64
}

#[inline(always)]
fn row_digest(idx: u64, val: i64) -> u64 {
    let mixed = idx ^ (val as u64) ^ 0u64;
    splitmix64_mix(mixed.wrapping_add(GOLDEN))
}

#[derive(Clone, Copy)]
struct Acc {
    count: u64,
    sum: i128,
    min_v: i64,
    max_v: i64,
    digest: u64,
    idx_xor: u64,
    rows_seen: u64,
}

impl Acc {
    fn new() -> Self {
        Self {
            count: 0,
            sum: 0,
            min_v: i64::MAX,
            max_v: i64::MIN,
            digest: 0,
            idx_xor: 0,
            rows_seen: 0,
        }
    }
    fn see(&mut self, idx: u64) {
        self.rows_seen += 1;
        self.idx_xor ^= idx;
    }
    fn survive(&mut self, idx: u64, proj: i64) {
        self.count += 1;
        self.sum += proj as i128;
        if proj < self.min_v {
            self.min_v = proj;
        }
        if proj > self.max_v {
            self.max_v = proj;
        }
        self.digest ^= row_digest(idx, proj);
    }
    fn merge(self, o: Acc) -> Acc {
        Acc {
            count: self.count + o.count,
            sum: self.sum + o.sum,
            min_v: self.min_v.min(o.min_v),
            max_v: self.max_v.max(o.max_v),
            digest: self.digest ^ o.digest,
            idx_xor: self.idx_xor ^ o.idx_xor,
            rows_seen: self.rows_seen + o.rows_seen,
        }
    }
}

fn row_ab(i: u64) -> (i64, i64, i64, bool) {
    let a = lane_u64(i, 0) as i64;
    let b = lane_u64(i, 1) as i64;
    let c = lane_u64(i, 2) as i64;
    let bv = (lane_u64(i, 3) & 7) != 0;
    (a, b, c, bv)
}

fn scan_b(start: u64, end: u64) -> Acc {
    let mut acc = Acc::new();
    for i in start..end {
        let (a, b, c, bv) = row_ab(i);
        acc.see(i);
        if a > 100 && c < 500 && bv {
            acc.survive(i, wrap_proj(a, b));
        }
    }
    acc
}

fn scan_c(start: u64, end: u64, sel: u32) -> Acc {
    let mut acc = Acc::new();
    for i in start..end {
        let a = lane_u64(i, 0) as i64;
        let b = lane_u64(i, 1) as i64;
        let c32 = lane_u64(i, 2) as u32 as i32;
        let bv = (lane_u64(i, 3) & 7) != 0;
        acc.see(i);
        if ((a as u64) % 10000) < sel as u64 && bv {
            let proj = if a > 0 {
                wrap_proj(a, b)
            } else {
                (a as u64).wrapping_sub(c32 as i64 as u64) as i64
            };
            acc.survive(i, proj);
        }
    }
    acc
}

fn scan_a(tile: &[(i64, i64, i64, bool)], start: u64, end: u64) -> Acc {
    let t = tile.len() as u64;
    let mut acc = Acc::new();
    for i in start..end {
        let j = (i % t) as usize;
        let (a, b, c, bv) = tile[j];
        acc.see(i);
        if a > 100 && c < 500 && bv {
            acc.survive(i, wrap_proj(a, b));
        }
    }
    acc
}

fn arg(flag: &str, default: &str) -> String {
    let mut it = env::args().skip(1);
    while let Some(a) = it.next() {
        if a == flag {
            return it.next().unwrap_or_else(|| default.to_string());
        }
        if let Some(v) = a.strip_prefix(&(flag.to_string() + "=")) {
            return v.to_string();
        }
    }
    default.to_string()
}

fn main() {
    let cat = arg("--cat", "B");
    let n: u64 = arg("--n", "10000000").parse().unwrap();
    let nthreads: usize = arg("--threads", "1").parse().unwrap();
    let sel: u32 = arg("--sel", "1250").parse().unwrap();
    let tile_n: usize = arg("--tile", "65536").parse().unwrap();
    let ncpus = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1);

    let tile: Vec<(i64, i64, i64, bool)> = if cat.starts_with('A') || cat.starts_with('a') {
        (0..tile_n as u64).map(|i| row_ab(i)).collect()
    } else {
        Vec::new()
    };
    let unique_rows = if tile.is_empty() { n } else { tile_n as u64 };
    let unique_bytes = unique_rows * 24 + (unique_rows + 7) / 8;

    let base = n / nthreads as u64;
    let rem = n % nthreads as u64;
    let t0 = Instant::now();
    let handles: Vec<_> = (0..nthreads)
        .map(|t| {
            let start = (t as u64) * base + (t as u64).min(rem);
            let extra = if (t as u64) < rem { 1 } else { 0 };
            let end = start + base + extra;
            let cat = cat.clone();
            let tile = tile.clone();
            thread::spawn(move || {
                if cat.starts_with('A') || cat.starts_with('a') {
                    scan_a(&tile, start, end)
                } else if cat.starts_with('C') || cat.starts_with('c') {
                    scan_c(start, end, sel)
                } else {
                    scan_b(start, end)
                }
            })
        })
        .collect();
    let mut tot = Acc::new();
    for h in handles {
        tot = tot.merge(h.join().unwrap());
    }
    let elapsed = t0.elapsed();
    SINK.store(tot.digest ^ tot.count, Ordering::SeqCst);
    eprintln!(
        "SINK digest={:016x} count={} sink={:016x}",
        tot.digest,
        tot.count,
        SINK.load(Ordering::SeqCst)
    );
    let secs = elapsed.as_secs_f64();
    let sum_u = tot.sum as u128;
    println!("{{");
    println!("  \"engine\": \"rattle_mt_rust\",");
    println!("  \"compiler\": \"rustc\",");
    println!("  \"category\": \"{}\",", if cat.starts_with('A') || cat.starts_with('a') { "A" } else if cat.starts_with('C') || cat.starts_with('c') { "C" } else { "B" });
    println!("  \"isa_effective\": \"scalar\",");
    println!("  \"n_logical\": {},", n);
    println!("  \"n_unique\": {},", unique_rows);
    println!("  \"unique_bytes\": {},", unique_bytes);
    println!("  \"threads\": {},", nthreads);
    println!("  \"oversubscribed\": {},", if nthreads > ncpus { "true" } else { "false" });
    println!("  \"elapsed_ns\": {},", elapsed.as_nanos());
    println!("  \"seconds\": {:.9},", secs);
    println!("  \"logical_rows_per_sec\": {:.6},", if secs > 0.0 { n as f64 / secs } else { 0.0 });
    println!("  \"count\": {},", tot.count);
    println!("  \"sum_lo\": {},", (sum_u as u64));
    println!("  \"sum_hi\": {},", (sum_u >> 64) as u64);
    println!("  \"min\": {},", if tot.count > 0 { tot.min_v } else { 0 });
    println!("  \"max\": {},", if tot.count > 0 { tot.max_v } else { 0 });
    println!("  \"digest\": \"{:016x}\",", tot.digest);
    println!("  \"idx_xor\": \"{:016x}\",", tot.idx_xor);
    println!("  \"rows_seen\": {},", tot.rows_seen);
    println!("  \"partition_ok\": {},", if tot.rows_seen == n { "true" } else { "false" });
    println!("  \"rss_hwm_bytes\": 0,");
    println!("  \"volatile_sink\": \"{:016x}\",", SINK.load(Ordering::SeqCst));
    println!("  \"unverified_orchestration\": true");
    println!("}}");
}
