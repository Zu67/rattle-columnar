#!/usr/bin/env python3
"""Pass 2B Adversarial Benchmark Suite (Pillar 5):
Checkout-relative (zero hardcoded /workspace paths, zero numpy dependency).

Compares verified Level-5 Rattle kernels in phase3/superopt_worker against:
  - GCC 14.2.0 -O3 -march=native -fno-tree-vectorize (c_scalar_novec)
  - GCC 14.2.0 -O3 -march=native (c_autovec)
  - Hand-tuned C AVX2 (c_hand_avx2: _mm256_cmpgt_epi64 + _mm256_movemask_pd)
  - Hand-tuned C AVX-512 (c_hand_avx512: _mm512_cmpgt_epi64_mask + vpcompressq)
  - PyArrow 26.0.1 compute
  - DuckDB 2.0.1 (if installed; single-threaded SET threads=1 for apples-to-apples)
across:
  Suite 1: Uncompressed Filter+Project (PCG64 non-periodic signed i64, 1M & 4M rows, ~1/10/50/90% sel)
  Suite 2: Direct Dictionary-Encoded (4M rows, dlen 64 & 1024, ~10% & ~50% sel)
  Suite 3: Direct RLE-Encoded (4M rows, avg run len 16 / 256 / 4096, ~10% & ~50% sel)
  Suite 4: Like-for-like standalone /proc/<pid>/status VmHWM (1M & 4M rows)
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PHASE2 = REPO / "phase2"
WORKER_DIR = HERE / "superopt_worker"
RESULTS_DIR = HERE / "results"
DEFAULT_WORKER = HERE / "work" / "superopt_worker" / "superopt_worker"
PROC = "x86-64-v4+vbmi2+vnni+vpopcntdq"


def ensure_worker(worker_path: Path) -> Path:
    if worker_path.exists():
        return worker_path
    sys.path.insert(0, str(PHASE2))
    import rattle_driver as d  # noqa: E402
    res = d.verify_and_build_binary(
        "superopt_worker",
        str(WORKER_DIR / "main.rt"),
        str(worker_path.parent),
        specs=[("Lib.antt", str(WORKER_DIR / "specs_lib.antt"))],
        proofs=[
            ("Invariants.antt", str(WORKER_DIR / "invariants.antt")),
            ("PredTileAvx512.antt", str(WORKER_DIR / "proof_pred_tile_avx512.antt")),
            ("PredTileAvx2.antt", str(WORKER_DIR / "proof_pred_tile_avx2.antt")),
            ("Lib.antt", str(WORKER_DIR / "proof_lib.antt")),
        ],
        processor=PROC,
        o3=True,
    )
    print("Built superopt_worker (verdict -O3):", json.dumps(res["timings"]))
    return Path(res["binary"])


def sha256_bytes(buf) -> str:
    return hashlib.sha256(buf).hexdigest()[:16]


def summarize(ms_list: list[float], n_rows: int) -> dict:
    s = sorted(ms_list)
    med = statistics.median(s)
    return {
        "median_ms": round(med, 3),
        "min_ms": round(s[0], 3),
        "p95_ms": round(s[int(len(s) * 0.95)], 3),
        "stdev_ms": round(statistics.stdev(s), 3) if len(s) > 1 else 0.0,
        "mrows_per_s": round((n_rows / 1e6) / (med / 1e3), 2) if med > 0 else 0.0,
        "runs": len(s),
    }


def read_vmhwm_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except Exception:
        pass
    return -1


def sel_probs(target_sel: float):
    if target_sel >= 0.80:
        p_v, p_c = 0.95, 0.97
    else:
        p_v = 0.90
        p_c = 0.50 if target_sel <= 0.40 else 0.80
    p_a = min(0.99, target_sel / (p_v * p_c))
    return p_a, p_c, p_v


class WorkerClient:
    def __init__(self, binary: Path):
        self.fd = os.memfd_create("p2b_worker", 0)
        os.set_inheritable(self.fd, True)
        self.proc = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(self.fd,)
        )

    def call(self, op: int, n: int, aux: int = 0) -> int:
        op_fd = (op & 0xFFFF_FFFF) | ((self.fd & 0xFFFF_FFFF) << 32)
        self.proc.stdin.write(struct.pack("<QQQ", op_fd, n, aux))
        self.proc.stdin.flush()
        return struct.unpack("<Q", self.proc.stdout.read(8))[0]

    def load_uncomp(self, a, b, c, bm, n: int, op: int = 3, aux: int = 0):
        col_bytes = n * 8
        bm_bytes = (n + 7) // 8
        os.ftruncate(self.fd, col_bytes * 4 + bm_bytes)
        os.pwrite(self.fd, memoryview(a).cast("B"), 0)
        os.pwrite(self.fd, memoryview(b).cast("B"), col_bytes)
        os.pwrite(self.fd, memoryview(c).cast("B"), col_bytes * 2)
        os.pwrite(self.fd, memoryview(bm).cast("B"), col_bytes * 3)
        t0 = time.perf_counter()
        w = self.call(op, n, aux)
        e2e_ms = (time.perf_counter() - t0) * 1e3
        out_bytes = os.pread(self.fd, w * 8, col_bytes * 3 + bm_bytes) if w > 0 else b""
        return w, out_bytes, e2e_ms

    def load_dict(self, dict_a, dlen: int, codes, b, c, bm, n: int, op: int = 5):
        off_codes = dlen * 8
        off_b = off_codes + n * 4
        off_c = off_b + n * 8
        off_bv = off_c + n * 8
        off_out = off_bv + (n + 7) // 8
        os.ftruncate(self.fd, off_out + n * 8)
        os.pwrite(self.fd, memoryview(dict_a).cast("B")[:dlen * 8], 0)
        os.pwrite(self.fd, memoryview(codes).cast("B")[:n * 4], off_codes)
        os.pwrite(self.fd, memoryview(b).cast("B")[:n * 8], off_b)
        os.pwrite(self.fd, memoryview(c).cast("B")[:n * 8], off_c)
        os.pwrite(self.fd, memoryview(bm).cast("B")[:(n + 7) // 8], off_bv)
        t0 = time.perf_counter()
        w = self.call(op, n, dlen)
        e2e_ms = (time.perf_counter() - t0) * 1e3
        out_bytes = os.pread(self.fd, w * 8, off_out) if w > 0 else b""
        return w, out_bytes, e2e_ms

    def load_rle(self, rvals, rlens, n_runs: int, b, c, bm, n: int, op: int = 6):
        off_rl = n_runs * 8
        off_b = off_rl + n_runs * 4
        off_c = off_b + n * 8
        off_bv = off_c + n * 8
        off_out = off_bv + (n + 7) // 8
        os.ftruncate(self.fd, off_out + n * 8)
        os.pwrite(self.fd, memoryview(rvals).cast("B")[:n_runs * 8], 0)
        os.pwrite(self.fd, memoryview(rlens).cast("B")[:n_runs * 4], off_rl)
        os.pwrite(self.fd, memoryview(b).cast("B")[:n * 8], off_b)
        os.pwrite(self.fd, memoryview(c).cast("B")[:n * 8], off_c)
        os.pwrite(self.fd, memoryview(bm).cast("B")[:(n + 7) // 8], off_bv)
        t0 = time.perf_counter()
        w = self.call(op, n, n_runs)
        e2e_ms = (time.perf_counter() - t0) * 1e3
        out_bytes = os.pread(self.fd, w * 8, off_out) if w > 0 else b""
        return w, out_bytes, e2e_ms

    def bench_cached(self, op: int, n: int, warmup: int, iters: int) -> tuple[list[float], int]:
        w = 0
        for _ in range(warmup):
            w = self.call(op, n, 1)
        ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            w = self.call(op, n, 1)
            ms.append((time.perf_counter() - t0) * 1e3)
        return ms, w

    def vmhwm_kb(self) -> int:
        return read_vmhwm_kb(self.proc.pid)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        finally:
            os.close(self.fd)


def bench_fn(fn, warmup: int, iters: int):
    res = None
    for _ in range(warmup):
        res = fn()
    ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        ms.append((time.perf_counter() - t0) * 1e3)
    return ms, res



def bench_paired(fn_a, fn_b, warmup: int, iters: int):
    """EXT-03 paired alternating-order timing under one clock.
    Even iterations run (A, B); odd iterations run (B, A) to eliminate order/cache bias."""
    res_a = res_b = None
    for i in range(warmup):
        if i % 2 == 0:
            res_a = fn_a()
            res_b = fn_b()
        else:
            res_b = fn_b()
            res_a = fn_a()
    ms_a, ms_b = [], []
    for i in range(iters):
        if i % 2 == 0:
            t0 = time.perf_counter()
            res_a = fn_a()
            ms_a.append((time.perf_counter() - t0) * 1e3)
            t1 = time.perf_counter()
            res_b = fn_b()
            ms_b.append((time.perf_counter() - t1) * 1e3)
        else:
            t0 = time.perf_counter()
            res_b = fn_b()
            ms_b.append((time.perf_counter() - t0) * 1e3)
            t1 = time.perf_counter()
            res_a = fn_a()
            ms_a.append((time.perf_counter() - t1) * 1e3)
    return ms_a, ms_b, res_a, res_b

def arrow_i64_bytes(arr: pa.Array) -> bytes:
    return bytes(arr.buffers()[1])[:len(arr) * 8]


def main():
    ap = argparse.ArgumentParser(description="Pass 2B Pillar 5 adversarial benchmarks")
    ap.add_argument("--worker", default=None, help="Path to superopt_worker binary")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=7)
    args = ap.parse_args()

    worker_bin = ensure_worker(Path(args.worker) if args.worker else DEFAULT_WORKER)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="p2b_c_") as td:
        td_p = Path(td)
        so_novec = td_p / "libpass2_novec.so"
        so_vec = td_p / "libpass2_vec.so"
        rss_bin = td_p / "c_rss_probe"
        c_src = str(HERE / "c_baselines.c")
        subprocess.run(["gcc", "-O3", "-march=native", "-fno-tree-vectorize", "-shared", "-fPIC", "-o", str(so_novec), c_src], check=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so_vec), c_src], check=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-DSTANDALONE_RSS_PROBE", "-o", str(rss_bin), c_src], check=True)

        c_novec = ctypes.CDLL(str(so_novec))
        c_vec = ctypes.CDLL(str(so_vec))
        vp, sz, dbl, u64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_uint64
        for fn in (c_novec.c_fused_plain, c_vec.c_fused_plain, c_vec.c_hand_avx2, c_vec.c_hand_avx512):
            fn.argtypes = [vp, vp, vp, vp, vp, sz]
            fn.restype = sz
        c_vec.c_dict_decode.argtypes = [vp, vp, vp, sz]
        c_vec.c_dict_decode.restype = None
        c_vec.c_dict_decode_then_filter.argtypes = [vp, sz, vp, vp, vp, vp, vp, vp, sz]
        c_vec.c_dict_decode_then_filter.restype = sz
        c_vec.c_dict_direct.argtypes = [vp, sz, vp, vp, vp, vp, vp, vp, sz]
        c_vec.c_dict_direct.restype = sz
        c_vec.c_rle_decode.argtypes = [vp, vp, sz, vp]
        c_vec.c_rle_decode.restype = None
        c_vec.c_rle_decode_then_filter.argtypes = [vp, vp, sz, vp, vp, vp, vp, vp, sz]
        c_vec.c_rle_decode_then_filter.restype = sz
        c_vec.c_rle_direct.argtypes = [vp, vp, sz, vp, vp, vp, vp, sz]
        c_vec.c_rle_direct.restype = sz
        c_vec.c_gen_uncomp_pcg64.argtypes = [vp, vp, vp, vp, sz, dbl, dbl, dbl, u64]
        c_vec.c_gen_dict_pcg64.argtypes = [vp, sz, vp, vp, vp, vp, sz, dbl, dbl, dbl, u64]
        c_vec.c_gen_rle_pcg64.argtypes = [vp, vp, vp, vp, vp, sz, sz, dbl, dbl, dbl, u64]
        c_vec.c_gen_rle_pcg64.restype = sz

        gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
        report = {
            "meta": {
                "host": platform.platform(),
                "gcc": gcc_ver,
                "clang": None,
                "pyarrow": pa.__version__,
                "duckdb": duckdb.__version__ if HAS_DUCKDB else None,
                "duckdb_threads": 1 if HAS_DUCKDB else None,
                "warmup": args.warmup,
                "iters": args.iters,
                "rng": "PCG64",
            },
            "suite1_uncompressed": {},
            "suite2_dict": {},
            "suite3_rle": {},
            "suite4_vmhwm": {},
        }

        con = duckdb.connect() if HAS_DUCKDB else None
        if con is not None:
            con.execute("SET threads=1")

        worker = WorkerClient(worker_bin)
        try:
            # =================================================================
            # SUITE 1: Uncompressed Filter + Project (1M & 4M, ~1/10/50/90% sel)
            # =================================================================
            for scale_label, n in [("1M", 1_048_576), ("4M", 4_194_304)]:
                report["suite1_uncompressed"][scale_label] = {}
                a = (ctypes.c_int64 * n)()
                b = (ctypes.c_int64 * n)()
                c = (ctypes.c_int64 * n)()
                bm = (ctypes.c_uint8 * ((n + 7) // 8))()
                out_c = (ctypes.c_int64 * n)()
                pa_ptr = ctypes.addressof(a)
                pb_ptr = ctypes.addressof(b)
                pc_ptr = ctypes.addressof(c)
                pbm_ptr = ctypes.addressof(bm)
                pout_ptr = ctypes.addressof(out_c)

                for sel_label, target_sel, seed in [
                    ("sel_1pct", 0.01, 101),
                    ("sel_10pct", 0.10, 102),
                    ("sel_50pct", 0.50, 103),
                    ("sel_90pct", 0.90, 104),
                ]:
                    p_a, p_c, p_v = sel_probs(target_sel)
                    c_vec.c_gen_uncomp_pcg64(pa_ptr, pb_ptr, pc_ptr, pbm_ptr, n, p_a, p_c, p_v, seed + n)
                    w_ref = c_vec.c_hand_avx512(pa_ptr, pb_ptr, pc_ptr, pbm_ptr, pout_ptr, n)
                    ref_hash = sha256_bytes(memoryview(out_c).cast("B")[:w_ref * 8])
                    actual_sel = round(100.0 * w_ref / n, 2)
                    entry = {"rows": n, "matched": int(w_ref), "actual_sel_pct": actual_sel, "ref_sha256": ref_hash, "variants": {}}

                    for cname, cfn in [
                        ("c_scalar_novec", c_novec.c_fused_plain),
                        ("c_autovec", c_vec.c_fused_plain),
                        ("c_hand_avx2", c_vec.c_hand_avx2),
                        ("c_hand_avx512", c_vec.c_hand_avx512),
                    ]:
                        ms, w_got = bench_fn(lambda f=cfn: f(pa_ptr, pb_ptr, pc_ptr, pbm_ptr, pout_ptr, n), args.warmup, args.iters)
                        assert w_got == w_ref and sha256_bytes(memoryview(out_c).cast("B")[:w_got * 8]) == ref_hash, f"{cname} hash mismatch!"
                        entry["variants"][cname] = summarize(ms, n)

                    # PyArrow 26.0.1
                    pa_a = pa.Array.from_buffers(pa.int64(), n, [None, pa.py_buffer(a)])
                    pa_b = pa.Array.from_buffers(pa.int64(), n, [pa.py_buffer(bm), pa.py_buffer(b)])
                    pa_c = pa.Array.from_buffers(pa.int64(), n, [None, pa.py_buffer(c)])

                    def run_pa():
                        m = pc.and_(pc.and_(pc.greater(pa_a, 100), pc.is_valid(pa_b)), pc.less(pa_c, 500))
                        return pc.add(pc.multiply(pc.filter(pa_a, m), 3), pc.filter(pa_b, m))

                    ms, pa_res = bench_fn(run_pa, args.warmup, args.iters)
                    assert len(pa_res) == w_ref and sha256_bytes(arrow_i64_bytes(pa_res)) == ref_hash, "PyArrow hash mismatch!"
                    entry["variants"]["pyarrow"] = summarize(ms, n)

                    # DuckDB 2.0.1 (single-threaded, pure in-memory Arrow scan)
                    if con is not None:
                        tbl = pa.table({"a": pa_a, "b": pa_b, "c": pa_c})
                        con.register("t", tbl)
                        def run_duck():
                            return con.sql("SELECT a * 3 + b AS res FROM t WHERE a > 100 AND c < 500 AND b IS NOT NULL").to_arrow_table()
                        ms, d_res = bench_fn(run_duck, args.warmup, args.iters)
                        d_arr = d_res.column(0).combine_chunks()
                        assert len(d_arr) == w_ref and sha256_bytes(arrow_i64_bytes(d_arr)) == ref_hash, "DuckDB hash mismatch!"
                        entry["variants"]["duckdb_1t"] = summarize(ms, n)
                        con.unregister("t")

                    # Rattle variants (verify output hash on e2e load, then time compute-only cached)
                    for rname, op_load, op_comp in [
                        ("rattle_scalar", 1, 11),
                        ("rattle_avx2", 2, 12),
                        ("rattle_avx512", 3, 13),
                    ]:
                        w_r, out_b, _ = worker.load_uncomp(a, b, c, bm, n, op=op_load)
                        assert w_r == w_ref and sha256_bytes(out_b) == ref_hash, f"{rname} hash mismatch!"
                        ms, w_c = worker.bench_cached(op_comp, n, args.warmup, args.iters)
                        assert w_c == w_ref
                        entry["variants"][rname] = summarize(ms, n)

                    w_d, out_d, _ = worker.load_uncomp(a, b, c, bm, n, op=4, aux=0)
                    assert w_d == w_ref and sha256_bytes(out_d) == ref_hash, "rattle_dispatch hash mismatch!"

                    report["suite1_uncompressed"][scale_label][sel_label] = entry
                    v = entry["variants"]
                    dk = f" | DuckDB {v['duckdb_1t']['median_ms']:6.2f}" if "duckdb_1t" in v else ""
                    print(
                        f"[S1 {scale_label} {sel_label:9s} ({actual_sel:5.2f}%)] "
                        f"C-novec {v['c_scalar_novec']['median_ms']:6.2f} | C-auto {v['c_autovec']['median_ms']:6.2f} | "
                        f"C-AVX2 {v['c_hand_avx2']['median_ms']:6.2f} | C-AVX512 {v['c_hand_avx512']['median_ms']:6.2f} | "
                        f"RT-scal {v['rattle_scalar']['median_ms']:6.2f} | RT-AVX2 {v['rattle_avx2']['median_ms']:6.2f} | "
                        f"RT-AVX512 {v['rattle_avx512']['median_ms']:6.2f} | PA {v['pyarrow']['median_ms']:6.2f}{dk} ms"
                    )

            # =================================================================
            # SUITE 2: Direct Dictionary Encoded (4M rows, dlen 64 & 1024)
            # =================================================================
            n = 4_194_304
            b = (ctypes.c_int64 * n)()
            c = (ctypes.c_int64 * n)()
            bm = (ctypes.c_uint8 * ((n + 7) // 8))()
            out_c = (ctypes.c_int64 * n)()
            dec_a = (ctypes.c_int64 * n)()
            codes = (ctypes.c_uint32 * n)()
            pb_ptr, pc_ptr, pbm_ptr = ctypes.addressof(b), ctypes.addressof(c), ctypes.addressof(bm)
            pout_ptr, pdec_ptr, pcod_ptr = ctypes.addressof(out_c), ctypes.addressof(dec_a), ctypes.addressof(codes)

            for dlen in (64, 1024):
                dict_a = (ctypes.c_int64 * dlen)()
                dict_pass = (ctypes.c_uint8 * dlen)()
                pda_ptr, pdp_ptr = ctypes.addressof(dict_a), ctypes.addressof(dict_pass)
                for sel_label, target_sel, seed in [("sel_10pct", 0.10, 201), ("sel_50pct", 0.50, 202)]:
                    key = f"d{dlen}_{sel_label}"
                    p_a, p_c, p_v = sel_probs(target_sel)
                    c_vec.c_gen_dict_pcg64(pda_ptr, dlen, pcod_ptr, pb_ptr, pc_ptr, pbm_ptr, n, p_a, p_c, p_v, seed + dlen)
                    w_ref = c_vec.c_dict_decode_then_filter(pda_ptr, dlen, pcod_ptr, pb_ptr, pc_ptr, pbm_ptr, pdec_ptr, pout_ptr, n)
                    ref_hash = sha256_bytes(memoryview(out_c).cast("B")[:w_ref * 8])
                    actual_sel = round(100.0 * w_ref / n, 2)
                    entry = {"rows": n, "dlen": dlen, "matched": int(w_ref), "actual_sel_pct": actual_sel, "ref_sha256": ref_hash, "variants": {}}

                    # Verify C ordered outputs outside timing
                    w_g = c_vec.c_dict_direct(pda_ptr, dlen, pdp_ptr, pcod_ptr, pb_ptr, pc_ptr, pbm_ptr, pout_ptr, n)
                    assert w_g == w_ref and sha256_bytes(memoryview(out_c).cast("B")[:w_g * 8]) == ref_hash
                    w_g = c_vec.c_dict_decode_then_filter(pda_ptr, dlen, pcod_ptr, pb_ptr, pc_ptr, pbm_ptr, pdec_ptr, pout_ptr, n)
                    assert w_g == w_ref and sha256_bytes(memoryview(out_c).cast("B")[:w_g * 8]) == ref_hash

                    # Paired alternating-order C timing under one clock
                    ms_dir, ms_dtf, w_dir, w_dtf = bench_paired(
                        lambda: c_vec.c_dict_direct(pda_ptr, dlen, pdp_ptr, pcod_ptr, pb_ptr, pc_ptr, pbm_ptr, pout_ptr, n),
                        lambda: c_vec.c_dict_decode_then_filter(pda_ptr, dlen, pcod_ptr, pb_ptr, pc_ptr, pbm_ptr, pdec_ptr, pout_ptr, n),
                        args.warmup, args.iters,
                    )
                    assert w_dir == w_ref and w_dtf == w_ref
                    entry["variants"]["c_dict_direct"] = summarize(ms_dir, n)
                    entry["variants"]["c_dict_decode_then_filter"] = summarize(ms_dtf, n)

                    # EXT-03: Verify BOTH Rattle direct (op 5) and sequential decode->AVX-512 scan (op 7) on identical encoded inputs outside timing
                    w_rd, out_rd, _ = worker.load_dict(dict_a, dlen, codes, b, c, bm, n, op=5)
                    assert w_rd == w_ref and sha256_bytes(out_rd) == ref_hash, f"rattle_dict_direct mismatch on {key}"
                    w_rs, out_rs, _ = worker.load_dict(dict_a, dlen, codes, b, c, bm, n, op=7)
                    assert w_rs == w_ref and sha256_bytes(out_rs) == ref_hash, f"rattle_dict_decode_then_scan mismatch on {key}"

                    # Paired alternating-order Rattle timing under one clock on identical cached encoded buffers (op 15 vs op 17)
                    ms_rd, ms_rs, w_c15, w_c17 = bench_paired(
                        lambda: worker.call(15, n, 1),
                        lambda: worker.call(17, n, 1),
                        args.warmup, args.iters,
                    )
                    assert w_c15 == w_ref and w_c17 == w_ref
                    entry["variants"]["rattle_dict_direct"] = summarize(ms_rd, n)
                    entry["variants"]["rattle_dict_decode_then_scan"] = summarize(ms_rs, n)
                    entry["paired_ext03"] = {
                        "order_alternated": True,
                        "rattle_direct_ms": [round(x, 3) for x in ms_rd],
                        "rattle_decode_then_scan_ms": [round(x, 3) for x in ms_rs],
                        "rattle_ratio_decode_over_direct": [round(b_ / a_, 3) for a_, b_ in zip(ms_rd, ms_rs)],
                        "c_direct_ms": [round(x, 3) for x in ms_dir],
                        "c_decode_then_filter_ms": [round(x, 3) for x in ms_dtf],
                    }

                    report["suite2_dict"][key] = entry
                    v = entry["variants"]
                    print(
                        f"[S2 Dict {key:15s} ({actual_sel:5.2f}%)] "
                        f"C-dec+AVX512 {v['c_dict_decode_then_filter']['median_ms']:6.2f} | "
                        f"C-direct {v['c_dict_direct']['median_ms']:6.2f} | "
                        f"RT-dec->AVX512 {v['rattle_dict_decode_then_scan']['median_ms']:6.2f} | "
                        f"RT-direct {v['rattle_dict_direct']['median_ms']:6.2f} ms"
                    )

            # =================================================================
            # SUITE 3: Direct RLE Encoded (4M rows, avg run len 16/256/4096)
            # =================================================================
            rvals = (ctypes.c_int64 * n)()
            rlens = (ctypes.c_uint32 * n)()
            prv_ptr, prl_ptr = ctypes.addressof(rvals), ctypes.addressof(rlens)
            for avg_run in (16, 256, 4096):
                for sel_label, target_sel, seed in [("sel_10pct", 0.10, 301), ("sel_50pct", 0.50, 302)]:
                    key = f"run{avg_run}_{sel_label}"
                    p_a, p_c, p_v = sel_probs(target_sel)
                    n_runs = c_vec.c_gen_rle_pcg64(prv_ptr, prl_ptr, pb_ptr, pc_ptr, pbm_ptr, n, avg_run, p_a, p_c, p_v, seed + avg_run)
                    w_ref = c_vec.c_rle_decode_then_filter(prv_ptr, prl_ptr, n_runs, pb_ptr, pc_ptr, pbm_ptr, pdec_ptr, pout_ptr, n)
                    ref_hash = sha256_bytes(memoryview(out_c).cast("B")[:w_ref * 8])
                    actual_sel = round(100.0 * w_ref / n, 2)
                    entry = {"rows": n, "avg_run": avg_run, "n_runs": int(n_runs), "matched": int(w_ref), "actual_sel_pct": actual_sel, "ref_sha256": ref_hash, "variants": {}}

                    # Verify C ordered outputs outside timing
                    w_g = c_vec.c_rle_direct(prv_ptr, prl_ptr, n_runs, pb_ptr, pc_ptr, pbm_ptr, pout_ptr, n)
                    assert w_g == w_ref and sha256_bytes(memoryview(out_c).cast("B")[:w_g * 8]) == ref_hash
                    w_g = c_vec.c_rle_decode_then_filter(prv_ptr, prl_ptr, n_runs, pb_ptr, pc_ptr, pbm_ptr, pdec_ptr, pout_ptr, n)
                    assert w_g == w_ref and sha256_bytes(memoryview(out_c).cast("B")[:w_g * 8]) == ref_hash

                    # Paired alternating-order C timing under one clock
                    ms_dir, ms_dtf, w_dir, w_dtf = bench_paired(
                        lambda: c_vec.c_rle_direct(prv_ptr, prl_ptr, n_runs, pb_ptr, pc_ptr, pbm_ptr, pout_ptr, n),
                        lambda: c_vec.c_rle_decode_then_filter(prv_ptr, prl_ptr, n_runs, pb_ptr, pc_ptr, pbm_ptr, pdec_ptr, pout_ptr, n),
                        args.warmup, args.iters,
                    )
                    assert w_dir == w_ref and w_dtf == w_ref
                    entry["variants"]["c_rle_direct"] = summarize(ms_dir, n)
                    entry["variants"]["c_rle_decode_then_filter"] = summarize(ms_dtf, n)

                    # EXT-03: Verify BOTH Rattle direct (op 6) and sequential decode->AVX-512 scan (op 8) on identical encoded inputs outside timing
                    w_rr, out_rr, _ = worker.load_rle(rvals, rlens, n_runs, b, c, bm, n, op=6)
                    assert w_rr == w_ref and sha256_bytes(out_rr) == ref_hash, f"rattle_rle_direct mismatch on {key}"
                    w_rs, out_rs, _ = worker.load_rle(rvals, rlens, n_runs, b, c, bm, n, op=8)
                    assert w_rs == w_ref and sha256_bytes(out_rs) == ref_hash, f"rattle_rle_decode_then_scan mismatch on {key}"

                    # Paired alternating-order Rattle timing under one clock on identical cached encoded buffers (op 16 vs op 18)
                    ms_rr, ms_rs, w_c16, w_c18 = bench_paired(
                        lambda: worker.call(16, n, 1),
                        lambda: worker.call(18, n, 1),
                        args.warmup, args.iters,
                    )
                    assert w_c16 == w_ref and w_c18 == w_ref
                    entry["variants"]["rattle_rle_direct"] = summarize(ms_rr, n)
                    entry["variants"]["rattle_rle_decode_then_scan"] = summarize(ms_rs, n)
                    entry["paired_ext03"] = {
                        "order_alternated": True,
                        "rattle_direct_ms": [round(x, 3) for x in ms_rr],
                        "rattle_decode_then_scan_ms": [round(x, 3) for x in ms_rs],
                        "rattle_ratio_decode_over_direct": [round(b_ / a_, 3) for a_, b_ in zip(ms_rr, ms_rs)],
                        "c_direct_ms": [round(x, 3) for x in ms_dir],
                        "c_decode_then_filter_ms": [round(x, 3) for x in ms_dtf],
                    }

                    report["suite3_rle"][key] = entry
                    v = entry["variants"]
                    print(
                        f"[S3 RLE  {key:17s} ({actual_sel:5.2f}%, {n_runs:6d} runs)] "
                        f"C-dec+AVX512 {v['c_rle_decode_then_filter']['median_ms']:6.2f} | "
                        f"C-direct {v['c_rle_direct']['median_ms']:6.2f} | "
                        f"RT-dec->AVX512 {v['rattle_rle_decode_then_scan']['median_ms']:6.2f} | "
                        f"RT-direct {v['rattle_rle_direct']['median_ms']:6.2f} ms"
                    )
        finally:
            worker.close()

        # =====================================================================
        # SUITE 4: Like-for-like standalone /proc/<pid>/status VmHWM (1M & 4M)
        # =====================================================================
        for scale_label, n in [("1M", 1_048_576), ("4M", 4_194_304)]:
            c_probe = json.loads(subprocess.check_output([str(rss_bin), str(n)], text=True))
            a = (ctypes.c_int64 * n)()
            b = (ctypes.c_int64 * n)()
            c = (ctypes.c_int64 * n)()
            bm = (ctypes.c_uint8 * ((n + 7) // 8))()
            p_a, p_c, p_v = sel_probs(0.10)
            c_vec.c_gen_uncomp_pcg64(ctypes.addressof(a), ctypes.addressof(b), ctypes.addressof(c), ctypes.addressof(bm), n, p_a, p_c, p_v, 400 + n)
            w_fresh = WorkerClient(worker_bin)
            try:
                w_fresh.load_uncomp(a, b, c, bm, n, op=3)
                rt_kb = w_fresh.vmhwm_kb()
            finally:
                w_fresh.close()
            report["suite4_vmhwm"][scale_label] = {
                "rows": n,
                "metric": "proc_status_VmHWM",
                "c_standalone_vmhwm_kb": c_probe["vmhwm_kb"],
                "rattle_worker_vmhwm_kb": rt_kb,
            }
            print(f"[S4 VmHWM {scale_label}] C standalone: {c_probe['vmhwm_kb']} KB ({c_probe['vmhwm_kb']/1024:.1f} MiB) | Rattle superopt_worker: {rt_kb} KB ({rt_kb/1024:.1f} MiB)")

    out_path = RESULTS_DIR / "pass2b_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
