#!/usr/bin/env python3
"""Benchmark Experiment 3A: Fused RLE + 10-bit FOR + Dictionary decode + filter + project."""
import ctypes, json, statistics, struct, time
import os
HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
WORK = os.environ.get("RATTLE_COLUMNAR_WORK", os.path.join(PHASE2, "work"))
RESULTS = os.path.join(PHASE2, "results")
import pyarrow as pa
import pyarrow.compute as pc

r_prim = ctypes.CDLL(os.path.join(WORK, "col_lib_so", "libcol_lib.so"))
r_enc = ctypes.CDLL(os.path.join(WORK, "fused_encoded_so", "libfused_encoded.so"))
c_prim = ctypes.CDLL(os.path.join(WORK, "libcol_c.so"))
c_enc = ctypes.CDLL(os.path.join(WORK, "libfused_encoded_c.so"))

vp, sz, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64

r_prim.col_pack_u10.argtypes = [vp, sz, vp, sz]; r_prim.col_pack_u10.restype = sz
r_prim.col_unpack_u10.argtypes = [vp, sz, sz, vp, sz]; r_prim.col_unpack_u10.restype = sz
r_prim.col_dict_decode_i32_i64.argtypes = [vp, sz, vp, sz, vp, sz]; r_prim.col_dict_decode_i32_i64.restype = sz
r_prim.col_rle_decode_i64.argtypes = [vp, sz, vp, sz, vp, sz]; r_prim.col_rle_decode_i64.restype = sz
r_prim.col_fused_filter_project_i64.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz, vp, sz]; r_prim.col_fused_filter_project_i64.restype = sz

r_enc.col_fused_encoded_query.argtypes = [vp, sz, vp, sz, vp, sz, i64, vp, sz, vp, sz, vp, sz, vp, sz, sz]
r_enc.col_fused_encoded_query.restype = sz

c_prim.c_fused_scalar.argtypes = [vp, vp, vp, vp, vp, sz]; c_prim.c_fused_scalar.restype = sz
c_prim.c_rle_decode_i64.argtypes = [vp, vp, sz, vp, sz]; c_prim.c_rle_decode_i64.restype = sz
c_prim.c_dict_decode_i32_i64.argtypes = [vp, sz, vp, sz, vp]; c_prim.c_dict_decode_i32_i64.restype = sz
c_prim.c_unpack_u10.argtypes = [vp, sz, vp]; c_prim.c_unpack_u10.restype = sz
c_enc.c_fused_encoded_query.argtypes = [vp, vp, sz, vp, i64, vp, vp, sz, vp, vp, sz]; c_enc.c_fused_encoded_query.restype = sz

def bench(fn, warmup=2, iters=12):
    for _ in range(warmup): res = fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return {"min_us": round(ts[0], 2), "p50_us": round(statistics.median(ts), 2), "p95_us": round(ts[int(len(ts)*0.95)], 2)}, res

def run_3a(n: int, iters: int):
    # Generate encoded columns (tile of 4096 rows repeated):
    # c: RLE runs of length 32 (25% of runs < 500, 75% >= 500)
    # a: 10-bit FOR with base=0, values in 0..511 (80% > 100)
    # b: 256-entry dictionary, 20% nulls
    tile_n = 4096
    reps = n // tile_n
    a_u32_tile = bytes(struct.pack(f"<{tile_n}I", *[((i * 1103515245 + 12345) & 511) for i in range(tile_n)]))
    a_u32_buf = pa.py_buffer(a_u32_tile * reps)
    a_packed = pa.allocate_buffer((n // 4) * 5)
    r_prim.col_pack_u10(a_u32_buf.address, n, a_packed.address, len(a_packed))

    runs_per_tile = tile_n // 32
    c_val_tile = bytes(struct.pack(f"<{runs_per_tile}q", *[100 if (r % 4 == 0) else 800 for r in range(runs_per_tile)]))
    c_run_tile = bytes(struct.pack(f"<{runs_per_tile}I", *[32 for _ in range(runs_per_tile)]))
    n_runs = runs_per_tile * reps
    c_vals_buf = pa.py_buffer(c_val_tile * reps)
    c_runs_buf = pa.py_buffer(c_run_tile * reps)

    b_dict_buf = pa.py_buffer(struct.pack("<256q", *[i * 137 + 19 for i in range(256)]))
    b_codes_tile = bytes(struct.pack(f"<{tile_n}i", *[((i * 2654435761) & 255) for i in range(tile_n)]))
    b_codes_buf = pa.py_buffer(b_codes_tile * reps)
    bv_tile = bytearray(tile_n // 8)
    for i in range(tile_n):
        if i % 5 != 0: bv_tile[i >> 3] |= (1 << (i & 7))
    bm_bytes = n // 8
    bv_buf = pa.py_buffer(bytes(bv_tile) * reps)

    out_buf = pa.allocate_buffer(n * 8)
    out_c = pa.allocate_buffer(n * 8)

    # Encoded input size vs uncompressed size
    enc_bytes = len(a_packed) + n_runs * 12 + n * 4 + 256 * 8 + bm_bytes
    raw_bytes = 3 * n * 8 + bm_bytes

    # 1. Fused Rattle on encoded (0 intermediate uncompressed bytes!)
    t_r_fused, rn = bench(lambda: r_enc.col_fused_encoded_query(
        c_vals_buf.address, n_runs, c_runs_buf.address, n_runs,
        a_packed.address, len(a_packed), 0,
        b_codes_buf.address, n, b_dict_buf.address, 256,
        bv_buf.address, bm_bytes, out_buf.address, n, n
    ), iters=iters)
    ref_bytes = bytes(out_buf)[:rn * 8]

    # 2. Fused C on encoded
    t_c_fused, cn = bench(lambda: c_enc.c_fused_encoded_query(
        c_vals_buf.address, c_runs_buf.address, n_runs,
        a_packed.address, 0, b_codes_buf.address, b_dict_buf.address, 256,
        bv_buf.address, out_c.address, n
    ), iters=iters)
    assert cn == rn and bytes(out_c)[:cn * 8] == ref_bytes

    # 3. Unfused decode-all -> PyArrow compute
    def unfused_pyarrow():
        tmp_a32 = pa.allocate_buffer(n * 4)
        tmp_b = pa.allocate_buffer(n * 8)
        tmp_c = pa.allocate_buffer(n * 8)
        r_prim.col_unpack_u10(a_packed.address, len(a_packed), n, tmp_a32.address, n)
        r_prim.col_dict_decode_i32_i64(b_codes_buf.address, n, b_dict_buf.address, 256, tmp_b.address, n)
        r_prim.col_rle_decode_i64(c_vals_buf.address, n_runs, c_runs_buf.address, n_runs, tmp_c.address, n)
        pa_a = pc.cast(pa.Array.from_buffers(pa.uint32(), n, [None, tmp_a32]), pa.int64())
        pa_b = pa.Array.from_buffers(pa.int64(), n, [bv_buf, tmp_b])
        pa_c = pa.Array.from_buffers(pa.int64(), n, [None, tmp_c])
        mask = pc.and_(pc.and_(pc.greater(pa_a, 100), pc.is_valid(pa_b)), pc.less(pa_c, 500))
        return pc.add(pc.multiply(pc.filter(pa_a, mask), 3), pc.filter(pa_b, mask))

    t_unfused_pa, pa_res = bench(unfused_pyarrow, warmup=1, iters=iters)
    assert len(pa_res) == rn and bytes(pa_res.buffers()[1])[:rn * 8] == ref_bytes

    # 4. Unfused decode-all -> Rattle fused filter+project
    def unfused_rattle():
        tmp_a32 = pa.allocate_buffer(n * 4)
        tmp_b = pa.allocate_buffer(n * 8)
        tmp_c = pa.allocate_buffer(n * 8)
        r_prim.col_unpack_u10(a_packed.address, len(a_packed), n, tmp_a32.address, n)
        pa_a64 = pc.cast(pa.Array.from_buffers(pa.uint32(), n, [None, tmp_a32]), pa.int64())
        r_prim.col_dict_decode_i32_i64(b_codes_buf.address, n, b_dict_buf.address, 256, tmp_b.address, n)
        r_prim.col_rle_decode_i64(c_vals_buf.address, n_runs, c_runs_buf.address, n_runs, tmp_c.address, n)
        return r_prim.col_fused_filter_project_i64(
            pa_a64.buffers()[1].address, n, tmp_b.address, n, tmp_c.address, n, bv_buf.address, bm_bytes, out_buf.address, n
        )

    t_unfused_r, urn = bench(unfused_rattle, warmup=1, iters=iters)
    assert urn == rn

    return {
        "n": n, "selected": rn,
        "encoded_input_mb": round(enc_bytes / 1e6, 2),
        "uncompressed_cols_mb": round(raw_bytes / 1e6, 2),
        "compression_ratio": round(raw_bytes / enc_bytes, 2),
        "unfused_decode_then_pyarrow": {**t_unfused_pa, "inter_mb": round((raw_bytes + n*4) / 1e6, 2)},
        "unfused_decode_then_rattle_fused": {**t_unfused_r, "inter_mb": round((raw_bytes + n*4) / 1e6, 2)},
        "fused_on_encoded_c_o3": {**t_c_fused, "inter_mb": 0.0},
        "fused_on_encoded_rattle_so": {**t_r_fused, "inter_mb": 0.0},
    }

res = {"128K_L3": run_3a(131_072, 15), "8M_DRAM": run_3a(8_388_608, 7)}
with open(os.path.join(RESULTS, "fused_encoded_bench.json"), "w") as f:
    json.dump(res, f, indent=2)

for lbl, s in res.items():
    print(f"=== 3A {lbl} (N={s['n']:,}, sel={s['selected']:,}, encoded={s['encoded_input_mb']} MB vs raw={s['uncompressed_cols_mb']} MB, {s['compression_ratio']}x) ===")
    pa_p50 = s["unfused_decode_then_pyarrow"]["p50_us"]
    for k in ["unfused_decode_then_pyarrow", "unfused_decode_then_rattle_fused", "fused_on_encoded_c_o3", "fused_on_encoded_rattle_so"]:
        d = s[k]
        print(f"  {k:<36} p50={d['p50_us']:>10.1f} us  ({pa_p50/d['p50_us']:>5.2f}x)  interm={d['inter_mb']:>6.2f} MB")
