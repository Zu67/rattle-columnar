#!/usr/bin/env python3
"""Benchmark Experiment 3B: Verified streaming zlib decompression fused with filter + project."""
import ctypes, json, os, statistics, struct, subprocess, time, zlib
HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
WORK = os.environ.get("RATTLE_COLUMNAR_WORK", os.path.join(PHASE2, "work"))
RESULTS = os.path.join(PHASE2, "results")
import pyarrow as pa
import pyarrow.compute as pc

ZLIB_WORKER = os.path.join(WORK, "fused_zlib_stream", "fused_zlib_stream")
rlib = ctypes.CDLL(os.path.join(WORK, "col_lib_so", "libcol_lib.so"))
vp, sz = ctypes.c_void_p, ctypes.c_size_t
rlib.col_fused_filter_project_i64.argtypes = [vp, sz, vp, sz, vp, sz, vp, sz, vp, sz]
rlib.col_fused_filter_project_i64.restype = sz

PAGE_ROWS = 2048
COL_BYTES = PAGE_ROWS * 8
BM_BYTES = PAGE_ROWS // 8
PAGE_BYTES = COL_BYTES * 3 + BM_BYTES  # 49,408 bytes

def make_compressed_pages(n_pages: int):
    # Realistic semi-compressible columnar pages (varying slightly per page so zlib can't just memorize)
    pages_comp = []
    raw_a_parts, raw_b_parts, raw_c_parts, raw_bv_parts = [], [], [], []
    base_a = [((i * 1103515245 + 12345) & 511) for i in range(PAGE_ROWS)]
    base_b = [((i * 2654435761) & 65535) for i in range(PAGE_ROWS)]
    base_c = [((i * 214013 + 2531011) % 2000) for i in range(PAGE_ROWS)]
    bv = bytearray(BM_BYTES)
    for i in range(PAGE_ROWS):
        if i % 5 != 0: bv[i >> 3] |= (1 << (i & 7))
    bv_bytes = bytes(bv)

    # Pre-build 8 slightly distinct pages and cycle them
    variants = []
    for v in range(8):
        ab = struct.pack(f"<{PAGE_ROWS}q", *[(x + v) & 511 for x in base_a])
        bb = struct.pack(f"<{PAGE_ROWS}q", *[(x + v * 7) & 65535 for x in base_b])
        cb = struct.pack(f"<{PAGE_ROWS}q", *[(x + v * 3) % 2000 for x in base_c])
        raw_page = ab + bb + cb + bv_bytes
        comp_page = zlib.compress(raw_page, level=6)
        variants.append((ab, bb, cb, bv_bytes, comp_page))

    stream = bytearray()
    for p in range(n_pages):
        ab, bb, cb, bvb, cp = variants[p & 7]
        pages_comp.append(cp)
        stream += struct.pack("<I", len(cp)) + cp
    return bytes(stream), pages_comp

def bench(fn, warmup=1, iters=7):
    for _ in range(warmup): res = fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return {"min_us": round(ts[0], 2), "p50_us": round(statistics.median(ts), 2), "p95_us": round(ts[int(len(ts)*0.95)], 2)}, res

def run_3b(n_pages: int, iters: int):
    n = n_pages * PAGE_ROWS
    uncomp_total = n_pages * PAGE_BYTES
    stream, pages_comp = make_compressed_pages(n_pages)
    comp_total = len(stream)

    # 1. Python zlib.decompress all pages + materialize Arrow columns -> PyArrow compute
    def py_zlib_then_pyarrow():
        a_parts, b_parts, c_parts, bv_parts = [], [], [], []
        for cp in pages_comp:
            raw = zlib.decompress(cp)
            a_parts.append(raw[:COL_BYTES])
            b_parts.append(raw[COL_BYTES:COL_BYTES*2])
            c_parts.append(raw[COL_BYTES*2:COL_BYTES*3])
            bv_parts.append(raw[COL_BYTES*3:])
        a_buf = pa.py_buffer(b"".join(a_parts))
        b_buf = pa.py_buffer(b"".join(b_parts))
        c_buf = pa.py_buffer(b"".join(c_parts))
        bv_buf = pa.py_buffer(b"".join(bv_parts))
        pa_a = pa.Array.from_buffers(pa.int64(), n, [None, a_buf])
        pa_b = pa.Array.from_buffers(pa.int64(), n, [bv_buf, b_buf])
        pa_c = pa.Array.from_buffers(pa.int64(), n, [None, c_buf])
        mask = pc.and_(pc.and_(pc.greater(pa_a, 100), pc.is_valid(pa_b)), pc.less(pa_c, 500))
        return pc.add(pc.multiply(pc.filter(pa_a, mask), 3), pc.filter(pa_b, mask))

    t_pa, ref_arr = bench(py_zlib_then_pyarrow, warmup=1, iters=iters)
    ref_len = len(ref_arr)
    ref_bytes = bytes(ref_arr.buffers()[1])[:ref_len * 8]

    # 2. Python zlib.decompress all pages -> Rattle fused .so
    out_buf = pa.allocate_buffer(n * 8)
    def py_zlib_then_rattle_so():
        a_parts, b_parts, c_parts, bv_parts = [], [], [], []
        for cp in pages_comp:
            raw = zlib.decompress(cp)
            a_parts.append(raw[:COL_BYTES])
            b_parts.append(raw[COL_BYTES:COL_BYTES*2])
            c_parts.append(raw[COL_BYTES*2:COL_BYTES*3])
            bv_parts.append(raw[COL_BYTES*3:])
        a_buf = pa.py_buffer(b"".join(a_parts))
        b_buf = pa.py_buffer(b"".join(b_parts))
        c_buf = pa.py_buffer(b"".join(c_parts))
        bv_buf = pa.py_buffer(b"".join(bv_parts))
        return rlib.col_fused_filter_project_i64(
            a_buf.address, n, b_buf.address, n, c_buf.address, n, bv_buf.address, n // 8, out_buf.address, n
        )

    t_rso, rso_n = bench(py_zlib_then_rattle_so, warmup=1, iters=iters)
    assert rso_n == ref_len and bytes(out_buf)[:rso_n * 8] == ref_bytes

    # 3. Verified Rattle streaming zlib+filter+project (verdict -O3, peak uncompressed RAM = 49.4 KB!)
    memfd = os.memfd_create("rattle_zlib")
    os.ftruncate(memfd, comp_total + n * 8)
    os.pwrite(memfd, stream, 0)
    proc = subprocess.Popen([ZLIB_WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(memfd,))

    def worker_call(op: int, arg2: int):
        hdr = struct.pack("<QQQ", (arg2 << 32) | op, comp_total, n_pages)
        proc.stdin.write(hdr)
        proc.stdin.flush()
        return struct.unpack("<Q", proc.stdout.read(8))[0]

    t_v_e2e, vn = bench(lambda: worker_call(1, memfd), warmup=1, iters=iters)
    got = os.pread(memfd, vn * 8, comp_total)
    assert vn == ref_len and got == ref_bytes

    # Pure in-memory streaming compute inside verified binary
    inner_k = 3
    t_v_comp, vc_n = bench(lambda: worker_call(11, inner_k), warmup=1, iters=iters)
    assert vc_n == ref_len
    t_v_comp_1 = {k: round(v / inner_k, 2) for k, v in t_v_comp.items()}

    proc.stdin.close()
    proc.wait()
    os.close(memfd)

    return {
        "n_rows": n,
        "n_pages": n_pages,
        "selected": ref_len,
        "compressed_mb": round(comp_total / 1e6, 2),
        "uncompressed_mb": round(uncomp_total / 1e6, 2),
        "compression_ratio": round(uncomp_total / comp_total, 2),
        "py_zlib_then_pyarrow": {
            **t_pa, "peak_uncomp_mb": round(uncomp_total / 1e6, 2),
            "uncomp_mbs": round((uncomp_total / (t_pa["p50_us"] * 1e-6)) / 1e6, 1),
        },
        "py_zlib_then_rattle_so": {
            **t_rso, "peak_uncomp_mb": round(uncomp_total / 1e6, 2),
            "uncomp_mbs": round((uncomp_total / (t_rso["p50_us"] * 1e-6)) / 1e6, 1),
        },
        "rattle_verdict_stream_memfd_e2e": {
            **t_v_e2e, "peak_uncomp_mb": round(PAGE_BYTES / 1e6, 4),
            "memfd_transfer_mb": round((comp_total + ref_len * 8) / 1e6, 2),
            "uncomp_mbs": round((uncomp_total / (t_v_e2e["p50_us"] * 1e-6)) / 1e6, 1),
        },
        "rattle_verdict_stream_compute": {
            **t_v_comp_1, "peak_uncomp_mb": round(PAGE_BYTES / 1e6, 4),
            "uncomp_mbs": round((uncomp_total / (t_v_comp_1["p50_us"] * 1e-6)) / 1e6, 1),
        },
    }

out = {
    "1M_rows_512pages": run_3b(512, iters=7),
    "4M_rows_2048pages": run_3b(2048, iters=5),
}
with open(os.path.join(RESULTS, "fused_zlib_bench.json"), "w") as f:
    json.dump(out, f, indent=2)

for lbl, s in out.items():
    print(f"=== 3B {lbl} (comp={s['compressed_mb']} MB, uncomp={s['uncompressed_mb']} MB, ratio={s['compression_ratio']}x, sel={s['selected']:,}) ===")
    pa_p50 = s["py_zlib_then_pyarrow"]["p50_us"]
    for k in ["py_zlib_then_pyarrow", "py_zlib_then_rattle_so", "rattle_verdict_stream_memfd_e2e", "rattle_verdict_stream_compute"]:
        d = s[k]
        print(f"  {k:<34} p50={d['p50_us']/1000:>7.2f} ms ({pa_p50/d['p50_us']:>4.2f}x)  {d['uncomp_mbs']:>6.1f} MB/s  peak_uncomp={d['peak_uncomp_mb']:>7.4f} MB")
