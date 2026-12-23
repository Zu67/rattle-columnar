#!/usr/bin/env python3
"""Full 5-Tier Benchmark (A vs B vs C vs D vs E) for:
  SELECT (a * 3 + b) AS result FROM data WHERE a > 100 AND b IS NOT NULL AND c < 500
  (20% nulls in b, ~16% selectivity, tested at 128K rows L3-resident and 8M rows DRAM-bound).
"""
import ctypes
import json
import os
import statistics
import struct
import subprocess
import time
import pyarrow as pa
import pyarrow.compute as pc

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
WORK = os.environ.get("RATTLE_COLUMNAR_WORK", os.path.join(PHASE2, "work"))
RESULTS = os.path.join(PHASE2, "results")
rlib = ctypes.CDLL(os.path.join(WORK, "col_lib_so", "libcol_lib.so"))
clib = ctypes.CDLL(os.path.join(WORK, "libcol_c.so"))
WORKER_BIN = os.path.join(WORK, "avx512_col_worker", "avx512_col_worker")

c_vp, c_sz, c_i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64

rlib.col_cmp_gt_i64_bitmap.argtypes = [c_vp, c_sz, c_i64, c_vp, c_sz]; rlib.col_cmp_gt_i64_bitmap.restype = c_sz
rlib.col_cmp_lt_i64_bitmap.argtypes = [c_vp, c_sz, c_i64, c_vp, c_sz]; rlib.col_cmp_lt_i64_bitmap.restype = c_sz
rlib.col_bitmap_and.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_bitmap_and.restype = c_sz
rlib.col_filter_by_bitmap_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_filter_by_bitmap_i64.restype = c_sz
rlib.col_mul3_add_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_mul3_add_i64.restype = c_sz
rlib.col_fused_filter_project_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_fused_filter_project_i64.restype = c_sz

clib.c_fused_scalar.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_sz]; clib.c_fused_scalar.restype = c_sz
clib.c_fused_avx512.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_sz]; clib.c_fused_avx512.restype = c_sz

def bench(fn, warmup=3, iters=15):
    for _ in range(warmup):
        res = fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return {
        "min_us": round(ts[0], 2),
        "p50_us": round(statistics.median(ts), 2),
        "p95_us": round(ts[int(len(ts) * 0.95)], 2),
    }, res

def make_dataset(n: int):
    # Deterministic, ~16% selectivity: a in [0..511] (a>100 => ~80%), c in [0..1999] (c<500 => ~25%), b 20% null => ~0.8*0.25*0.8 = 16%
    # Build via C-speed struct or list comprehension (fast even for 8M? For 8M let's generate via PyArrow/bytes!)
    # Fast deterministic generation using repeated 4096-row tile with varied offsets so there's no cache trickery
    tile_n = 4096
    a_tile = bytes(struct.pack(f"<{tile_n}q", *[((i * 1103515245 + 12345) & 511) for i in range(tile_n)]))
    b_tile = bytes(struct.pack(f"<{tile_n}q", *[((i * 2654435761) & 65535) for i in range(tile_n)]))
    c_tile = bytes(struct.pack(f"<{tile_n}q", *[((i * 214013 + 2531011) % 2000) for i in range(tile_n)]))
    bv_tile = bytearray(tile_n // 8)
    for i in range(tile_n):
        if i % 5 != 0:
            bv_tile[i >> 3] |= (1 << (i & 7))
    reps = n // tile_n
    a_buf = pa.py_buffer(a_tile * reps)
    b_buf = pa.py_buffer(b_tile * reps)
    c_buf = pa.py_buffer(c_tile * reps)
    bv_buf = pa.py_buffer(bytes(bv_tile) * reps)
    pa_a = pa.Array.from_buffers(pa.int64(), n, [None, a_buf])
    pa_b = pa.Array.from_buffers(pa.int64(), n, [bv_buf, b_buf])
    pa_c = pa.Array.from_buffers(pa.int64(), n, [None, c_buf])
    return pa_a, pa_b, pa_c, a_buf, b_buf, c_buf, bv_buf

def run_tier_a(pa_a, pa_b, pa_c):
    m1 = pc.greater(pa_a, 100)
    m2 = pc.is_valid(pa_b)
    m3 = pc.less(pa_c, 500)
    mask = pc.and_(pc.and_(m1, m2), m3)
    fa = pc.filter(pa_a, mask)
    fb = pc.filter(pa_b, mask)
    return pc.add(pc.multiply(fa, 3), fb)

def run_tier_c(a_buf, b_buf, c_buf, bv_buf, n, bm_bytes):
    # Separate Rattle primitives across Python/Arrow boundary, materializing intermediates
    bm_a = pa.allocate_buffer(bm_bytes)
    bm_c = pa.allocate_buffer(bm_bytes)
    bm_ac = pa.allocate_buffer(bm_bytes)
    bm_all = pa.allocate_buffer(bm_bytes)
    fa = pa.allocate_buffer(n * 8)
    fb = pa.allocate_buffer(n * 8)
    out = pa.allocate_buffer(n * 8)
    rlib.col_cmp_gt_i64_bitmap(a_buf.address, n, 100, bm_a.address, bm_bytes)
    rlib.col_cmp_lt_i64_bitmap(c_buf.address, n, 500, bm_c.address, bm_bytes)
    rlib.col_bitmap_and(bm_a.address, bm_bytes, bm_c.address, bm_bytes, bm_ac.address, bm_bytes)
    rlib.col_bitmap_and(bm_ac.address, bm_bytes, bv_buf.address, bm_bytes, bm_all.address, bm_bytes)
    cnt_a = rlib.col_filter_by_bitmap_i64(a_buf.address, n, bm_all.address, bm_bytes, fa.address, n)
    cnt_b = rlib.col_filter_by_bitmap_i64(b_buf.address, n, bm_all.address, bm_bytes, fb.address, n)
    assert cnt_a == cnt_b
    rlib.col_mul3_add_i64(fa.address, cnt_a, fb.address, cnt_b, out.address, n)
    return cnt_a, out

def run_suite(n: int, iters: int):
    pa_a, pa_b, pa_c, a_buf, b_buf, c_buf, bv_buf = make_dataset(n)
    bm_bytes = (n + 7) // 8
    # Reference answer from PyArrow (Tier A)
    ref_arr = run_tier_a(pa_a, pa_b, pa_c)
    ref_len = len(ref_arr)
    ref_bytes = bytes(ref_arr.buffers()[1])[:ref_len * 8]
    selectivity = ref_len / n
    # Effective memory traffic: reading a (8B) + c (8B) + bv (0.125B) + b (8B*sel or 8B) + writing out (8B*sel)
    # Standard bandwidth definition: total logical input+output bytes = 3*8*n + n/8 + ref_len*8
    total_io_bytes = 3 * 8 * n + bm_bytes + ref_len * 8

    out_buf = pa.allocate_buffer(n * 8)

    # A: PyArrow separate compute ops
    t_a, _ = bench(lambda: run_tier_a(pa_a, pa_b, pa_c), warmup=2, iters=iters)

    # B1: C scalar -O3 -march=native
    t_b1, b1_n = bench(lambda: clib.c_fused_scalar(a_buf.address, b_buf.address, c_buf.address, bv_buf.address, out_buf.address, n), warmup=3, iters=iters)
    assert b1_n == ref_len and bytes(out_buf)[:b1_n*8] == ref_bytes

    # B2: C explicit AVX-512 intrinsics (vpcompressq / compressstoreu)
    t_b2, b2_n = bench(lambda: clib.c_fused_avx512(a_buf.address, b_buf.address, c_buf.address, bv_buf.address, out_buf.address, n), warmup=3, iters=iters)
    assert b2_n == ref_len and bytes(out_buf)[:b2_n*8] == ref_bytes

    # C: Separate Rattle verified primitives across Python/Arrow boundary
    t_c, (c_n, c_out) = bench(lambda: run_tier_c(a_buf, b_buf, c_buf, bv_buf, n, bm_bytes), warmup=2, iters=iters)
    assert c_n == ref_len and bytes(c_out)[:c_n*8] == ref_bytes

    # D1: Fused scalar Rattle zero-copy .so
    t_d1, d1_n = bench(lambda: rlib.col_fused_filter_project_i64(a_buf.address, n, b_buf.address, n, c_buf.address, n, bv_buf.address, bm_bytes, out_buf.address, n), warmup=3, iters=iters)
    assert d1_n == ref_len and bytes(out_buf)[:d1_n*8] == ref_bytes

    # D2 & E: Persistent verdict-verified worker (scalar D2 + proved AVX-512 asm fn E)
    memfd = os.memfd_create("rattle_ae")
    col_bytes = n * 8
    total_shm = col_bytes * 3 + bm_bytes + col_bytes
    os.ftruncate(memfd, total_shm)
    os.pwrite(memfd, bytes(a_buf), 0)
    os.pwrite(memfd, bytes(b_buf), col_bytes)
    os.pwrite(memfd, bytes(c_buf), col_bytes * 2)
    os.pwrite(memfd, bytes(bv_buf), col_bytes * 3)

    proc = subprocess.Popen(
        [WORKER_BIN],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        pass_fds=(memfd,),
    )
    def worker_call(op: int, arg2: int, n_val: int) -> int:
        hdr = struct.pack("<QQ", (arg2 << 32) | op, n_val)
        proc.stdin.write(hdr)
        proc.stdin.flush()
        resp = proc.stdout.read(8)
        return struct.unpack("<Q", resp)[0]

    # End-to-end memfd (pread + compute + pwrite)
    t_d2_e2e, d2_n = bench(lambda: worker_call(1, memfd, n), warmup=2, iters=iters)
    got_d2 = os.pread(memfd, d2_n * 8, col_bytes * 3 + bm_bytes)
    assert d2_n == ref_len and got_d2 == ref_bytes

    t_e_e2e, e_n = bench(lambda: worker_call(2, memfd, n), warmup=2, iters=iters)
    got_e = os.pread(memfd, e_n * 8, col_bytes * 3 + bm_bytes)
    assert e_n == ref_len and got_e == ref_bytes

    # Pure verified compute inside worker (zero memfd copy — isolates scalar vs proved AVX-512 asm fn!)
    inner_k = 50 if n <= 200_000 else 5
    def bench_worker_compute(op_code: int):
        # Warmup
        w = worker_call(op_code, 2, n)
        assert w == ref_len
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            w = worker_call(op_code, inner_k, n)
            dt_us = (time.perf_counter() - t0) * 1e6 / inner_k
            ts.append(dt_us)
        ts.sort()
        return {
            "min_us": round(ts[0], 2),
            "p50_us": round(statistics.median(ts), 2),
            "p95_us": round(ts[int(len(ts) * 0.95)], 2),
        }

    t_d2_compute = bench_worker_compute(11)
    t_e_compute = bench_worker_compute(12)

    proc.stdin.close()
    proc.wait()
    os.close(memfd)

    def add_bw(rec, inter_bytes, inter_bufs):
        bw = (total_io_bytes / (rec["p50_us"] * 1e-6)) / 1e9
        return {**rec, "bw_gbs": round(bw, 2), "inter_bytes": inter_bytes, "inter_bufs": inter_bufs}

    return {
        "n": n,
        "selected": ref_len,
        "selectivity": round(selectivity, 4),
        "total_io_bytes": total_io_bytes,
        "A_pyarrow_unfused": add_bw(t_a, 5 * bm_bytes + 3 * ref_len * 8, 8),
        "B1_c_fused_scalar": add_bw(t_b1, 0, 0),
        "B2_c_fused_avx512": add_bw(t_b2, 0, 0),
        "C_rattle_unfused_so": add_bw(t_c, 4 * bm_bytes + 2 * n * 8, 6),
        "D1_rattle_fused_scalar_so": add_bw(t_d1, 0, 0),
        "D2_rattle_verdict_scalar_compute": add_bw(t_d2_compute, 0, 0),
        "D2_rattle_verdict_scalar_memfd_e2e": add_bw(t_d2_e2e, total_shm, 5),
        "E_rattle_verdict_avx512_compute": add_bw(t_e_compute, 256, 1),
        "E_rattle_verdict_avx512_memfd_e2e": add_bw(t_e_e2e, total_shm + 256, 6),
    }

out = {
    "128K_L3": run_suite(131_072, iters=15),
    "8M_DRAM": run_suite(8_388_608, iters=7),
}

with open(os.path.join(RESULTS, "bench_ae.json"), "w") as f:
    json.dump(out, f, indent=2)

for label, s in out.items():
    print()
    print(f"=== {label} (N={s['n']:,}, selected={s['selected']:,}, sel={s['selectivity']*100:.1f}%) ===")
    print(f"{'Tier':<38} {'p50 us':>10} {'min us':>10} {'GB/s':>8} {'vs PyArrow':>11} {'Interm MB':>10}")
    print("-" * 92)
    pa_p50 = s["A_pyarrow_unfused"]["p50_us"]
    for k in [
        "A_pyarrow_unfused",
        "B1_c_fused_scalar",
        "B2_c_fused_avx512",
        "C_rattle_unfused_so",
        "D1_rattle_fused_scalar_so",
        "D2_rattle_verdict_scalar_compute",
        "D2_rattle_verdict_scalar_memfd_e2e",
        "E_rattle_verdict_avx512_compute",
        "E_rattle_verdict_avx512_memfd_e2e",
    ]:
        d = s[k]
        print(f"{k:<38} {d['p50_us']:>10.1f} {d['min_us']:>10.1f} {d['bw_gbs']:>8.2f} {pa_p50/d['p50_us']:>10.2f}x {d['inter_bytes']/1e6:>9.2f}")
