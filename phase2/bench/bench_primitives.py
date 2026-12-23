#!/usr/bin/env python3
"""Benchmark all 9 verified Rattle columnar primitive families vs PyArrow & C (-O3 -march=native)."""
import ctypes
import json
import os
import statistics
import time
import pyarrow as pa
import pyarrow.compute as pc

N = 1_000_000
ITERS = 15
WARMUP = 3

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
WORK = os.environ.get("RATTLE_COLUMNAR_WORK", os.path.join(PHASE2, "work"))
RESULTS = os.path.join(PHASE2, "results")
rlib = ctypes.CDLL(os.path.join(WORK, "col_lib_so", "libcol_lib.so"))
clib = ctypes.CDLL(os.path.join(WORK, "libcol_c.so"))

c_vp = ctypes.c_void_p
c_sz = ctypes.c_size_t
c_i64 = ctypes.c_int64
c_i32 = ctypes.c_int32
c_u8 = ctypes.c_uint8

# Bind Rattle C-ABI signatures (slices lower to ptr, len)
rlib.col_bitmap_and.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_bitmap_and.restype = c_sz
rlib.col_bitmap_popcount.argtypes = [c_vp, c_sz, c_sz]; rlib.col_bitmap_popcount.restype = c_sz
rlib.col_cmp_gt_i64_bitmap.argtypes = [c_vp, c_sz, c_i64, c_vp, c_sz]; rlib.col_cmp_gt_i64_bitmap.restype = c_sz
rlib.col_mul3_add_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_mul3_add_i64.restype = c_sz
rlib.col_filter_gt_to_sel.argtypes = [c_vp, c_sz, c_i64, c_vp, c_sz]; rlib.col_filter_gt_to_sel.restype = c_sz
rlib.col_take_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_take_i64.restype = c_sz
rlib.col_filter_by_bitmap_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_filter_by_bitmap_i64.restype = c_sz
rlib.col_case_when_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_case_when_i64.restype = c_sz
rlib.col_utf8_prefix_match_count.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_utf8_prefix_match_count.restype = c_sz
rlib.col_utf8_byte_scan_count.argtypes = [c_vp, c_sz, c_u8]; rlib.col_utf8_byte_scan_count.restype = c_sz
rlib.col_pack_u10.argtypes = [c_vp, c_sz, c_vp, c_sz]; rlib.col_pack_u10.restype = c_sz
rlib.col_unpack_u10.argtypes = [c_vp, c_sz, c_sz, c_vp, c_sz]; rlib.col_unpack_u10.restype = c_sz
rlib.col_dict_decode_i32_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_dict_decode_i32_i64.restype = c_sz
rlib.col_rle_decode_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_rle_decode_i64.restype = c_sz
rlib.col_fused_filter_project_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; rlib.col_fused_filter_project_i64.restype = c_sz

# Bind C baselines
clib.c_bitmap_and.argtypes = [c_vp, c_sz, c_vp, c_vp]; clib.c_bitmap_and.restype = c_sz
clib.c_bitmap_popcount.argtypes = [c_vp, c_sz]; clib.c_bitmap_popcount.restype = c_sz
clib.c_cmp_gt_i64_bitmap.argtypes = [c_vp, c_sz, c_i64, c_vp]; clib.c_cmp_gt_i64_bitmap.restype = c_sz
clib.c_mul3_add_i64.argtypes = [c_vp, c_vp, c_sz, c_vp]; clib.c_mul3_add_i64.restype = c_sz
clib.c_filter_gt_to_sel.argtypes = [c_vp, c_sz, c_i64, c_vp]; clib.c_filter_gt_to_sel.restype = c_sz
clib.c_take_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp]; clib.c_take_i64.restype = c_sz
clib.c_filter_by_bitmap_i64.argtypes = [c_vp, c_sz, c_vp, c_vp]; clib.c_filter_by_bitmap_i64.restype = c_sz
clib.c_case_when_i64.argtypes = [c_vp, c_sz, c_vp, c_vp, c_vp, c_vp, c_sz, c_vp, c_vp]; clib.c_case_when_i64.restype = c_sz
clib.c_utf8_prefix_match_count.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]; clib.c_utf8_prefix_match_count.restype = c_sz
clib.c_utf8_byte_scan_count.argtypes = [c_vp, c_sz, c_u8]; clib.c_utf8_byte_scan_count.restype = c_sz
clib.c_pack_u10.argtypes = [c_vp, c_sz, c_vp]; clib.c_pack_u10.restype = c_sz
clib.c_unpack_u10.argtypes = [c_vp, c_sz, c_vp]; clib.c_unpack_u10.restype = c_sz
clib.c_dict_decode_i32_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp]; clib.c_dict_decode_i32_i64.restype = c_sz
clib.c_rle_decode_i64.argtypes = [c_vp, c_vp, c_sz, c_vp, c_sz]; clib.c_rle_decode_i64.restype = c_sz

def bench(fn):
    for _ in range(WARMUP):
        res = fn()
    ts = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        res = fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return {
        "min_us": round(ts[0], 2),
        "p50_us": round(statistics.median(ts), 2),
        "p95_us": round(ts[int(len(ts) * 0.95)], 2),
    }, res

# Prepare Arrow test buffers (1M rows)
import struct
a_vals = [((i * 1103515245 + 12345) & 0x3FF) for i in range(N)]
b_vals = [((i * 2654435761) & 0xFFFF) for i in range(N)]
c_vals = [((i * 214013 + 2531011) & 0x7FF) for i in range(N)]
pa_a = pa.array(a_vals, type=pa.int64())
pa_b = pa.array([None if (i % 5 == 0) else b_vals[i] for i in range(N)], type=pa.int64())
pa_b_nonnull = pa.array(b_vals, type=pa.int64())
pa_c = pa.array(c_vals, type=pa.int64())

bm_bytes = (N + 7) // 8
pa_bm1 = pa.array([(i % 5 != 0) for i in range(N)], type=pa.bool_())
pa_bm2 = pa.array([(i % 3 != 0) for i in range(N)], type=pa.bool_())
bm1_buf = pa_bm1.buffers()[1]
bm2_buf = pa_bm2.buffers()[1]
out_bm = pa.allocate_buffer(bm_bytes)
out_i64 = pa.allocate_buffer(N * 8)
out_i64_c = pa.allocate_buffer(N * 8)
sel_buf = pa.allocate_buffer(N * 4)
sel_buf_c = pa.allocate_buffer(N * 4)

results = {"N": N, "primitives": {}}

# 1. Bitmap AND
r_t, _ = bench(lambda: rlib.col_bitmap_and(bm1_buf.address, bm_bytes, bm2_buf.address, bm_bytes, out_bm.address, bm_bytes))
out_bm_r_snap = bytes(out_bm)
c_t, _ = bench(lambda: clib.c_bitmap_and(bm1_buf.address, bm_bytes, bm2_buf.address, out_bm.address))
assert bytes(out_bm) == out_bm_r_snap
pa_t, _ = bench(lambda: pc.and_(pa_bm1, pa_bm2))
results["primitives"]["bitmap_and"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t}

# 2. Bitmap Popcount
r_t, r_cnt = bench(lambda: rlib.col_bitmap_popcount(bm1_buf.address, bm_bytes, N))
c_t, c_cnt = bench(lambda: clib.c_bitmap_popcount(bm1_buf.address, N))
pa_t, pa_cnt = bench(lambda: pc.sum(pa_bm1).as_py())
assert r_cnt == c_cnt == pa_cnt
results["primitives"]["bitmap_popcount"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t, "verified_count": r_cnt}

# 3. Cmp GT i64 -> bitmap
r_t, _ = bench(lambda: rlib.col_cmp_gt_i64_bitmap(pa_a.buffers()[1].address, N, 100, out_bm.address, bm_bytes))
snap = bytes(out_bm)
c_t, _ = bench(lambda: clib.c_cmp_gt_i64_bitmap(pa_a.buffers()[1].address, N, 100, out_bm.address))
assert bytes(out_bm) == snap
pa_t, pa_gt = bench(lambda: pc.greater(pa_a, 100))
assert bytes(pa_gt.buffers()[1])[:bm_bytes] == snap
results["primitives"]["cmp_gt_i64_bitmap"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t}

# 4. Arithmetic mul3 + add
r_t, _ = bench(lambda: rlib.col_mul3_add_i64(pa_a.buffers()[1].address, N, pa_b_nonnull.buffers()[1].address, N, out_i64.address, N))
c_t, _ = bench(lambda: clib.c_mul3_add_i64(pa_a.buffers()[1].address, pa_b_nonnull.buffers()[1].address, N, out_i64_c.address))
assert bytes(out_i64) == bytes(out_i64_c)
pa_t, pa_arith = bench(lambda: pc.add(pc.multiply(pa_a, 3), pa_b_nonnull))
assert bytes(pa_arith.buffers()[1]) == bytes(out_i64)
results["primitives"]["mul3_add_i64"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t}

# 5. Filter GT -> selection vector
r_t, r_sel_n = bench(lambda: rlib.col_filter_gt_to_sel(pa_a.buffers()[1].address, N, 800, sel_buf.address, N))
c_t, c_sel_n = bench(lambda: clib.c_filter_gt_to_sel(pa_a.buffers()[1].address, N, 800, sel_buf_c.address))
assert r_sel_n == c_sel_n and bytes(sel_buf)[:r_sel_n*4] == bytes(sel_buf_c)[:c_sel_n*4]
pa_t, _ = bench(lambda: pc.indices_nonzero(pc.greater(pa_a, 800)))
results["primitives"]["filter_gt_to_sel"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t, "selected": r_sel_n}

# 6. Take / Gather i64
pa_sel = pa.Array.from_buffers(pa.uint32(), r_sel_n, [None, sel_buf])
r_t, r_tk = bench(lambda: rlib.col_take_i64(pa_b_nonnull.buffers()[1].address, N, sel_buf.address, r_sel_n, out_i64.address, N))
c_t, c_tk = bench(lambda: clib.c_take_i64(pa_b_nonnull.buffers()[1].address, N, sel_buf.address, r_sel_n, out_i64_c.address))
assert r_tk == c_tk and bytes(out_i64)[:r_tk*8] == bytes(out_i64_c)[:c_tk*8]
pa_t, pa_tk = bench(lambda: pc.take(pa_b_nonnull, pa_sel))
assert bytes(pa_tk.buffers()[1]) == bytes(out_i64)[:r_tk*8]
results["primitives"]["take_i64"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t}

# 7. Bitmap-driven filter
r_t, r_fn = bench(lambda: rlib.col_filter_by_bitmap_i64(pa_a.buffers()[1].address, N, bm1_buf.address, bm_bytes, out_i64.address, N))
c_t, c_fn = bench(lambda: clib.c_filter_by_bitmap_i64(pa_a.buffers()[1].address, N, bm1_buf.address, out_i64_c.address))
assert r_fn == c_fn and bytes(out_i64)[:r_fn*8] == bytes(out_i64_c)[:c_fn*8]
pa_t, pa_flt = bench(lambda: pc.filter(pa_a, pa_bm1))
assert bytes(pa_flt.buffers()[1]) == bytes(out_i64)[:r_fn*8]
results["primitives"]["filter_by_bitmap_i64"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t}

# 8. CASE WHEN with null propagation
pa_x = pa.array([None if (i % 7 == 0) else a_vals[i] for i in range(N)], type=pa.int64())
pa_y = pa.array([None if (i % 11 == 0) else b_vals[i] for i in range(N)], type=pa.int64())
out_v = pa.allocate_buffer(bm_bytes)
out_v_c = pa.allocate_buffer(bm_bytes)
r_t, _ = bench(lambda: rlib.col_case_when_i64(bm1_buf.address, bm_bytes, pa_x.buffers()[1].address, N, pa_x.buffers()[0].address, bm_bytes, pa_y.buffers()[1].address, N, pa_y.buffers()[0].address, bm_bytes, out_i64.address, N, out_v.address, bm_bytes))
c_t, _ = bench(lambda: clib.c_case_when_i64(bm1_buf.address, bm_bytes, pa_x.buffers()[1].address, pa_x.buffers()[0].address, pa_y.buffers()[1].address, pa_y.buffers()[0].address, N, out_i64_c.address, out_v_c.address))
assert bytes(out_i64) == bytes(out_i64_c) and bytes(out_v) == bytes(out_v_c)
pa_t, _ = bench(lambda: pc.if_else(pa_bm1, pa_x, pa_y))
results["primitives"]["case_when_i64"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t}

# 9. String UTF-8 prefix match & byte scan (500K strings)
N_STR = 500_000
str_pool = ["prod_alpha_001", "prod_beta_002", "dev_gamma_003", "staging_delta_4", "ops_epsilon_05"]
pa_str = pa.array([str_pool[i % 5] for i in range(N_STR)], type=pa.string())
off_buf = pa_str.buffers()[1]
dat_buf = pa_str.buffers()[2]
prefix = b"prod_"
p_buf = ctypes.create_string_buffer(prefix, len(prefix))
r_t, r_pm = bench(lambda: rlib.col_utf8_prefix_match_count(off_buf.address, N_STR + 1, dat_buf.address, len(dat_buf), ctypes.addressof(p_buf), len(prefix)))
c_t, c_pm = bench(lambda: clib.c_utf8_prefix_match_count(off_buf.address, N_STR + 1, dat_buf.address, len(dat_buf), ctypes.addressof(p_buf), len(prefix)))
pa_t, pa_pm = bench(lambda: pc.sum(pc.starts_with(pa_str, "prod_")).as_py())
assert r_pm == c_pm == pa_pm
results["primitives"]["utf8_prefix_match_500k"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t, "matches": r_pm}

r_t, r_bs = bench(lambda: rlib.col_utf8_byte_scan_count(dat_buf.address, len(dat_buf), ord('_')))
c_t, c_bs = bench(lambda: clib.c_utf8_byte_scan_count(dat_buf.address, len(dat_buf), ord('_')))
assert r_bs == c_bs
results["primitives"]["utf8_byte_scan_7MB"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": None, "matches": r_bs}

# 10. Bit packing & unpacking (10-bit, 1M u32 values)
u10_in = pa.array([i & 0x3FF for i in range(N)], type=pa.uint32())
packed_buf = pa.allocate_buffer((N // 4) * 5)
packed_buf_c = pa.allocate_buffer((N // 4) * 5)
unpacked_buf = pa.allocate_buffer(N * 4)
unpacked_buf_c = pa.allocate_buffer(N * 4)
r_t, _ = bench(lambda: rlib.col_pack_u10(u10_in.buffers()[1].address, N, packed_buf.address, len(packed_buf)))
c_t, _ = bench(lambda: clib.c_pack_u10(u10_in.buffers()[1].address, N, packed_buf_c.address))
assert bytes(packed_buf) == bytes(packed_buf_c)
results["primitives"]["pack_u10"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": None}

r_t, _ = bench(lambda: rlib.col_unpack_u10(packed_buf.address, len(packed_buf), N, unpacked_buf.address, N))
c_t, _ = bench(lambda: clib.c_unpack_u10(packed_buf.address, N, unpacked_buf_c.address))
assert bytes(unpacked_buf) == bytes(unpacked_buf_c) == bytes(u10_in.buffers()[1])
results["primitives"]["unpack_u10"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": None}

# 11. Dictionary decoding (1M i32 codes -> 256-entry i64 dict)
dict_vals = pa.array([i * 1000 + 7 for i in range(256)], type=pa.int64())
codes = pa.array([i & 0xFF for i in range(N)], type=pa.int32())
pa_dict_arr = pa.DictionaryArray.from_arrays(codes, dict_vals)
r_t, r_ok = bench(lambda: rlib.col_dict_decode_i32_i64(codes.buffers()[1].address, N, dict_vals.buffers()[1].address, 256, out_i64.address, N))
c_t, c_ok = bench(lambda: clib.c_dict_decode_i32_i64(codes.buffers()[1].address, N, dict_vals.buffers()[1].address, 256, out_i64_c.address))
assert r_ok == c_ok == N and bytes(out_i64) == bytes(out_i64_c)
pa_t, pa_dec = bench(lambda: pa_dict_arr.cast(pa.int64()))
assert bytes(pa_dec.buffers()[1]) == bytes(out_i64)
results["primitives"]["dict_decode_i32_i64"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": pa_t}

# 12. RLE decoding (100K runs of length 10 = 1M rows)
n_runs = N // 10
rle_v = pa.array([i * 3 for i in range(n_runs)], type=pa.int64())
rle_l = pa.array([10 for _ in range(n_runs)], type=pa.uint32())
r_t, r_pos = bench(lambda: rlib.col_rle_decode_i64(rle_v.buffers()[1].address, n_runs, rle_l.buffers()[1].address, n_runs, out_i64.address, N))
c_t, c_pos = bench(lambda: clib.c_rle_decode_i64(rle_v.buffers()[1].address, rle_l.buffers()[1].address, n_runs, out_i64_c.address, N))
assert r_pos == c_pos == N and bytes(out_i64) == bytes(out_i64_c)
results["primitives"]["rle_decode_i64"] = {"rattle_so": r_t, "c_o3": c_t, "pyarrow": None}

with open(os.path.join(RESULTS, "primitives_bench.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"{'Primitive':<26} {'Rattle .so p50':>15} {'C -O3 p50':>12} {'PyArrow p50':>14} {'Rattle vs PA':>13}")
print("-" * 85)
for name, d in results["primitives"].items():
    r_p50 = d["rattle_so"]["p50_us"]
    c_p50 = d["c_o3"]["p50_us"]
    pa_p50 = d["pyarrow"]["p50_us"] if d["pyarrow"] else None
    pa_s = f"{pa_p50:.1f} us" if pa_p50 is not None else "N/A"
    ratio = f"{pa_p50 / r_p50:.2f}x" if pa_p50 is not None else "N/A"
    print(f"{name:<26} {r_p50:>12.1f} us {c_p50:>9.1f} us {pa_s:>14} {ratio:>13}")
