#!/usr/bin/env python3
"""Milestone G2-B Pillar 5 Benchmark Suite:
Compares formally verified AVX-512 rattle_simd_compress (vpcompressq / vpcompressd)
batch Filter against hand-tuned GCC -O3 -march=native C AVX-512 vpcompressq/vpcompressd,
C scalar (-fno-tree-vectorize), PyArrow, and DuckDB (1-thread).

Rigor invariants (Pillar 5):
  - Pre-loaded in-memory buffers (no file I/O or marshaling inside timed loops)
  - Alternated paired execution order (Rattle vs C AVX-512 interleaved under one clock)
  - Outside-timing ordered SHA-256 verification of compacted outputs across ALL engines
    (including post-timing cached-buffer SHA-256 check on the Rattle worker)
  - Zero forbidden tokens audit + objdump -d disassembly audit on compress_worker
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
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
COMPRESS_DIR = HERE.parent
REPO = COMPRESS_DIR.parent
PHASE2 = REPO / "phase2"
WORKER_SRC = HERE / "worker"
RESULTS_DIR = HERE / "results"
PROC = "x86-64-v4+vbmi2+vnni+vpopcntdq"

FORBIDDEN_TOKENS = ["axiom", "admit", "sorry", "postulate", "unsafe", "trusted"]


def audit_zero_escape_hatches() -> dict:
    checked = []
    for p in sorted(WORKER_SRC.rglob("*")):
        if p.suffix in (".rt", ".antt") and p.is_file():
            txt = p.read_text()
            for tok in FORBIDDEN_TOKENS:
                if re.search(rf"\b{tok}\b", txt):
                    raise AssertionError(f"Forbidden token '{tok}' in {p}")
            for line in txt.splitlines():
                s = line.lstrip()
                if not (s.startswith("--") or s.startswith("//")) and "RattleAssembly" in line:
                    raise AssertionError(f"Forbidden RattleAssembly import in {p}: {line}")
            checked.append(str(p.relative_to(REPO)))
    return {"files_checked": len(checked), "forbidden_tokens": 0, "rattle_assembly_imports": 0}


def build_and_verify_worker(work_dir: Path) -> tuple[Path, dict]:
    sys.path.insert(0, str(PHASE2))
    import rattle_driver as d  # noqa: E402

    lib_g1 = d.verify_library(
        crate_name="rattle_simd_lib",
        root_rt=str(REPO / "rattle_simd_lib/src/lib.rt"),
        out_dir=str(work_dir / "rattle_simd_lib"),
        specs=[("Lib.antt", str(REPO / "rattle_simd_lib/specs/Lib.antt"))],
        proofs=[("Lib.antt", str(REPO / "rattle_simd_lib/proofs/Lib.antt"))],
        processor=PROC,
        threads=8,
    )
    lib_g2 = d.verify_library(
        crate_name="rattle_simd_compress",
        root_rt=str(COMPRESS_DIR / "src/lib.rt"),
        out_dir=str(work_dir / "rattle_simd_compress"),
        specs=[("Lib.antt", str(COMPRESS_DIR / "specs/Lib.antt"))],
        proofs=[("Lib.antt", str(COMPRESS_DIR / "proofs/Lib.antt"))],
        processor=PROC,
        threads=8,
    )
    bin_info = d.verify_and_build_binary(
        crate_name="compress_worker",
        root_rt=str(WORKER_SRC / "src/main.rt"),
        out_dir=str(work_dir / "compress_worker"),
        specs=[("Lib.antt", str(WORKER_SRC / "specs/Lib.antt"))],
        proofs=[
            ("Invariants.antt", str(WORKER_SRC / "proofs/Invariants.antt")),
            ("Lib.antt", str(WORKER_SRC / "proofs/Lib.antt")),
        ],
        deps=[lib_g1, lib_g2],
        processor=PROC,
        o3=True,
        threads=8,
    )
    timings = {
        "rattle_simd_lib": lib_g1["timings"],
        "rattle_simd_compress": lib_g2["timings"],
        "compress_worker": bin_info["timings"],
    }
    return Path(bin_info["binary"]), timings


def audit_objdump(binary: Path) -> dict:
    dis = subprocess.run(["objdump", "-d", str(binary)], capture_output=True, text=True, check=True).stdout
    counts = {
        "vpcompressq": len(re.findall(r"\bvpcompressq\b", dis)),
        "vpcompressd": len(re.findall(r"\bvpcompressd\b", dis)),
        "vpcmpltq": len(re.findall(r"\bvpcmpltq\b", dis)),
        "vpcmpltd": len(re.findall(r"\bvpcmpltd\b", dis)),
        "unsigned_vec_cmp": len(re.findall(r"\b(vpcmpltu|vpcmpgtu)\w*", dis)),
        "panicking_abort": dis.count("core::panicking::abort"),
    }
    assert counts["vpcompressq"] >= 1, f"Missing vpcompressq: {counts}"
    assert counts["vpcompressd"] >= 1, f"Missing vpcompressd: {counts}"
    assert counts["vpcmpltq"] >= 1, f"Missing vpcmpltq: {counts}"
    assert counts["vpcmpltd"] >= 1, f"Missing vpcmpltd: {counts}"
    assert counts["unsigned_vec_cmp"] == 0, f"Found unsigned vector compare: {counts}"
    assert counts["panicking_abort"] == 0, f"Found panicking abort: {counts}"
    return counts


def sha256_hex(buf) -> str:
    return hashlib.sha256(buf).hexdigest()


def summarize(ms_list: list[float], n_rows: int) -> dict:
    s = sorted(ms_list)
    med = statistics.median(s)
    q1 = statistics.quantiles(s, n=4)[0] if len(s) >= 4 else s[0]
    q3 = statistics.quantiles(s, n=4)[2] if len(s) >= 4 else s[-1]
    return {
        "median_ms": round(med, 4),
        "iqr_ms": round(q3 - q1, 4),
        "min_ms": round(s[0], 4),
        "p95_ms": round(s[int(len(s) * 0.95)], 4),
        "mrows_per_s": round((n_rows / 1e6) / (med / 1e3), 2) if med > 0 else 0.0,
        "samples_ms": [round(x, 4) for x in ms_list],
        "runs": len(s),
    }


def bench_paired(fn_a, fn_b, warmup: int, iters: int):
    for _ in range(warmup):
        fn_a()
        fn_b()
    ms_a, ms_b = [], []
    res_a = res_b = None
    for idx in range(iters):
        if idx % 2 == 0:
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


def bench_single(fn, warmup: int, iters: int):
    for _ in range(warmup):
        fn()
    ms = []
    res = None
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        ms.append((time.perf_counter() - t0) * 1e3)
    return ms, res


class CompressWorkerClient:
    def __init__(self, binary: Path):
        self.fd = os.memfd_create("g2b_compress_worker", 0)
        os.set_inheritable(self.fd, True)
        self.proc = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(self.fd,)
        )

    def call(self, op: int, n: int, aux_u64: int = 0) -> int:
        op_fd = (op & 0xFFFF_FFFF) | ((self.fd & 0xFFFF_FFFF) << 32)
        self.proc.stdin.write(struct.pack("<QQQ", op_fd, n, aux_u64 & 0xFFFF_FFFF_FFFF_FFFF))
        self.proc.stdin.flush()
        resp = self.proc.stdout.read(8)
        if len(resp) != 8:
            raise RuntimeError("compress_worker exited unexpectedly")
        return struct.unpack("<Q", resp)[0]

    def load_and_run(self, op: int, raw_in: bytes, n: int, elem_bytes: int, thresh_u64: int) -> tuple[int, bytes]:
        col_bytes = n * elem_bytes
        os.ftruncate(self.fd, col_bytes * 2)
        os.pwrite(self.fd, raw_in, 0)
        w = self.call(op, n, thresh_u64)
        if w == 0xFFFF_FFFF_FFFF_FFFF:
            raise RuntimeError(f"compress_worker returned error sentinel on op={op}")
        out = os.pread(self.fd, w * elem_bytes, col_bytes) if w > 0 else b""
        return w, out

    def dump_cached(self, op: int, n: int, elem_bytes: int) -> tuple[int, bytes]:
        col_bytes = n * elem_bytes
        w = self.call(op, n, 0)
        if w == 0xFFFF_FFFF_FFFF_FFFF:
            raise RuntimeError(f"compress_worker returned error sentinel on dump op={op}")
        out = os.pread(self.fd, w * elem_bytes, col_bytes) if w > 0 else b""
        return w, out

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        finally:
            os.close(self.fd)


def arrow_raw_bytes(arr: pa.Array, elem_bytes: int) -> bytes:
    if len(arr) == 0:
        return b""
    buf = arr.buffers()[1]
    off = arr.offset * elem_bytes
    return bytes(memoryview(buf)[off : off + len(arr) * elem_bytes])


def main() -> None:
    ap = argparse.ArgumentParser(description="Milestone G2-B Pillar 5 vpcompressq/vpcompressd benchmark")
    ap.add_argument("--work-dir", default="/tmp/rattle-g2b-work")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=9)
    args = ap.parse_args()

    trust_audit = audit_zero_escape_hatches()
    worker_bin, verify_timings = build_and_verify_worker(Path(args.work_dir))
    objdump_counts = audit_objdump(worker_bin)
    print("Verification OK:", json.dumps(verify_timings["compress_worker"]))
    print("objdump -d audit OK:", json.dumps(objdump_counts))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gcc_ver = subprocess.run(["gcc", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    cpu_model = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break

    results = {
        "meta": {
            "n_rows": args.n,
            "warmup": args.warmup,
            "iters": args.iters,
            "cpu_model": cpu_model,
            "platform": platform.platform(),
            "gcc_version": gcc_ver,
            "pyarrow_version": pa.__version__,
            "duckdb_version": duckdb.__version__ if HAS_DUCKDB else None,
            "processor": PROC,
            "trust_audit": trust_audit,
            "verify_timings": verify_timings,
            "objdump_counts": objdump_counts,
        },
        "i64": {},
        "i32": {},
    }

    selectivities = [
        ("1pct", 490_000),
        ("10pct", 400_000),
        ("50pct", 0),
        ("90pct", -400_000),
    ]

    with tempfile.TemporaryDirectory(prefix="g2b_c_") as td:
        td_p = Path(td)
        so_vec = td_p / "libcompress_vec.so"
        so_novec = td_p / "libcompress_novec.so"
        c_src = str(HERE / "c_compress_baseline.c")
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so_vec), c_src], check=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-fno-tree-vectorize", "-shared", "-fPIC", "-o", str(so_novec), c_src], check=True)

        c_vec = ctypes.CDLL(str(so_vec))
        c_novec = ctypes.CDLL(str(so_novec))
        vp, sz, i64_t, i32_t, u64_t = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_int32, ctypes.c_uint64

        c_vec.gen_pcg64_i64.argtypes = [vp, sz, u64_t]
        c_vec.gen_pcg64_i32.argtypes = [vp, sz, u64_t]
        c_vec.c_avx512_vpcompressq_i64.argtypes = [vp, i64_t, vp, sz]
        c_vec.c_avx512_vpcompressq_i64.restype = sz
        c_novec.c_scalar_filter_i64.argtypes = [vp, i64_t, vp, sz]
        c_novec.c_scalar_filter_i64.restype = sz

        c_vec.c_avx512_vpcompressd_8_i32.argtypes = [vp, i32_t, vp, sz]
        c_vec.c_avx512_vpcompressd_8_i32.restype = sz
        c_vec.c_avx512_vpcompressd_16_i32.argtypes = [vp, i32_t, vp, sz]
        c_vec.c_avx512_vpcompressd_16_i32.restype = sz
        c_novec.c_scalar_filter_i32.argtypes = [vp, i32_t, vp, sz]
        c_novec.c_scalar_filter_i32.restype = sz

        n = args.n
        a64 = (ctypes.c_int64 * n)()
        out64 = (ctypes.c_int64 * (n + 16))()
        c_vec.gen_pcg64_i64(a64, n, 0x2026122064)
        raw_a64 = bytes(memoryview(a64).cast("B"))
        pa_a64 = pa.Array.from_buffers(pa.int64(), n, [None, pa.py_buffer(raw_a64)])

        a32 = (ctypes.c_int32 * n)()
        out32 = (ctypes.c_int32 * (n + 16))()
        c_vec.gen_pcg64_i32(a32, n, 0x2026122032)
        raw_a32 = bytes(memoryview(a32).cast("B"))
        pa_a32 = pa.Array.from_buffers(pa.int32(), n, [None, pa.py_buffer(raw_a32)])

        con = None
        if HAS_DUCKDB:
            con = duckdb.connect()
            con.execute("SET threads=1")
            tbl64 = pa.table({"a": pa_a64})
            tbl32 = pa.table({"a": pa_a32})
            con.register("t64", tbl64)
            con.register("t32", tbl32)

        worker = CompressWorkerClient(worker_bin)
        try:
            # --- Verify cached_mode guard (F-041 regression check) ---
            assert worker.call(11, n, 0) == 0xFFFF_FFFF_FFFF_FFFF, "Uncached op 11 must fail"
            assert worker.call(12, n, 0) == 0xFFFF_FFFF_FFFF_FFFF, "Uncached op 12 must fail"

            # ==================== i64 BENCHMARK ====================
            print("\n=== i64 Batch Filter (N = 1,000,000, a[i] > thresh) ===")
            pa_ptr64 = ctypes.addressof(a64)
            po_ptr64 = ctypes.addressof(out64)
            for label, thresh in selectivities:
                thresh_u64 = struct.unpack("<Q", struct.pack("<q", thresh))[0]

                # 1. Reference & outside-timing ordered SHA-256 across ALL engines
                w_c512 = c_vec.c_avx512_vpcompressq_i64(pa_ptr64, thresh, po_ptr64, n)
                ref_hash = sha256_hex(memoryview(out64).cast("B")[: w_c512 * 8])

                w_cscal = c_novec.c_scalar_filter_i64(pa_ptr64, thresh, po_ptr64, n)
                assert w_cscal == w_c512 and sha256_hex(memoryview(out64).cast("B")[: w_cscal * 8]) == ref_hash

                w_rt, out_rt = worker.load_and_run(1, raw_a64, n, 8, thresh_u64)
                assert w_rt == w_c512 and sha256_hex(out_rt) == ref_hash, f"Rattle i64 SHA mismatch on {label}"

                # Cross-mode guard check: cached_mode is 1 (i64), so op 12 (i32) must reject!
                assert worker.call(12, n, 0) == 0xFFFF_FFFF_FFFF_FFFF, "Cross-mode op 12 must fail when cached_mode==1"

                pa_res = pc.filter(pa_a64, pc.greater(pa_a64, thresh))
                assert len(pa_res) == w_c512 and sha256_hex(arrow_raw_bytes(pa_res, 8)) == ref_hash

                if HAS_DUCKDB:
                    dk_res = con.sql(f"SELECT a FROM t64 WHERE a > {thresh}").to_arrow_table()["a"].combine_chunks()
                    assert len(dk_res) == w_c512 and sha256_hex(arrow_raw_bytes(dk_res, 8)) == ref_hash

                # 2. Alternated paired timing: Verified Rattle (cached op 11) vs C AVX-512 vpcompressq
                ms_rt, ms_c512, w_rt_p, w_c512_p = bench_paired(
                    lambda: worker.call(11, n, 0),
                    lambda: c_vec.c_avx512_vpcompressq_i64(pa_ptr64, thresh, po_ptr64, n),
                    args.warmup,
                    args.iters,
                )
                assert w_rt_p == w_c512 and w_c512_p == w_c512

                # Post-timing SHA-256 verification on cached Rattle output buffer (op 21)
                w_dump, out_dump = worker.dump_cached(21, n, 8)
                assert w_dump == w_c512 and sha256_hex(out_dump) == ref_hash

                # 3. Other baselines
                ms_cscal, _ = bench_single(lambda: c_novec.c_scalar_filter_i64(pa_ptr64, thresh, po_ptr64, n), args.warmup, args.iters)
                ms_pa, _ = bench_single(lambda: pc.filter(pa_a64, pc.greater(pa_a64, thresh)), args.warmup, args.iters)
                ms_dk = None
                if HAS_DUCKDB:
                    ms_dk, _ = bench_single(lambda: con.sql(f"SELECT a FROM t64 WHERE a > {thresh}").to_arrow_table(), args.warmup, args.iters)

                s_rt = summarize(ms_rt, n)
                s_c512 = summarize(ms_c512, n)
                s_cscal = summarize(ms_cscal, n)
                s_pa = summarize(ms_pa, n)
                s_dk = summarize(ms_dk, n) if ms_dk else None

                ratio_vs_c512 = round(s_rt["median_ms"] / s_c512["median_ms"], 3)
                results["i64"][label] = {
                    "thresh": thresh,
                    "matched": int(w_c512),
                    "actual_sel_pct": round(100.0 * w_c512 / n, 3),
                    "sha256": ref_hash,
                    "sha256_verified_all_engines": True,
                    "rattle_vs_c_avx512_ratio": ratio_vs_c512,
                    "variants": {
                        "rattle_avx512_vpcompressq": s_rt,
                        "c_avx512_vpcompressq": s_c512,
                        "c_scalar_novec": s_cscal,
                        "pyarrow": s_pa,
                        "duckdb_1t": s_dk,
                    },
                }
                print(
                    f"  {label:5s} (sel={100*w_c512/n:5.2f}%, sha={ref_hash[:12]}): "
                    f"Rattle={s_rt['median_ms']:.3f}ms ({s_rt['mrows_per_s']:.0f} M/s) | "
                    f"C_AVX512={s_c512['median_ms']:.3f}ms ({s_c512['mrows_per_s']:.0f} M/s) | "
                    f"ratio={ratio_vs_c512:.2f}x | C_scal={s_cscal['median_ms']:.3f}ms | "
                    f"PyArrow={s_pa['median_ms']:.3f}ms | DuckDB={s_dk['median_ms'] if s_dk else -1:.3f}ms"
                )

            # ==================== i32 BENCHMARK ====================
            print("\n=== i32 Batch Filter (N = 1,000,000, a[i] > thresh) ===")
            pa_ptr32 = ctypes.addressof(a32)
            po_ptr32 = ctypes.addressof(out32)
            for label, thresh in selectivities:
                thresh_u64 = struct.unpack("<I", struct.pack("<i", thresh))[0]

                w_c8 = c_vec.c_avx512_vpcompressd_8_i32(pa_ptr32, thresh, po_ptr32, n)
                ref_hash = sha256_hex(memoryview(out32).cast("B")[: w_c8 * 4])

                w_c16 = c_vec.c_avx512_vpcompressd_16_i32(pa_ptr32, thresh, po_ptr32, n)
                assert w_c16 == w_c8 and sha256_hex(memoryview(out32).cast("B")[: w_c16 * 4]) == ref_hash

                w_cscal = c_novec.c_scalar_filter_i32(pa_ptr32, thresh, po_ptr32, n)
                assert w_cscal == w_c8 and sha256_hex(memoryview(out32).cast("B")[: w_cscal * 4]) == ref_hash

                w_rt, out_rt = worker.load_and_run(2, raw_a32, n, 4, thresh_u64)
                assert w_rt == w_c8 and sha256_hex(out_rt) == ref_hash, f"Rattle i32 SHA mismatch on {label}"

                # Cross-mode guard check: cached_mode is 2 (i32), so op 11 (i64) must reject!
                assert worker.call(11, n, 0) == 0xFFFF_FFFF_FFFF_FFFF, "Cross-mode op 11 must fail when cached_mode==2"

                pa_res = pc.filter(pa_a32, pc.greater(pa_a32, thresh))
                assert len(pa_res) == w_c8 and sha256_hex(arrow_raw_bytes(pa_res, 4)) == ref_hash

                if HAS_DUCKDB:
                    dk_res = con.sql(f"SELECT a FROM t32 WHERE a > {thresh}").to_arrow_table()["a"].combine_chunks()
                    assert len(dk_res) == w_c8 and sha256_hex(arrow_raw_bytes(dk_res, 4)) == ref_hash

                # Alternated paired timing: Verified Rattle 8-lane (cached op 12) vs C AVX-512 8-lane vpcompressd
                ms_rt, ms_c8, w_rt_p, w_c8_p = bench_paired(
                    lambda: worker.call(12, n, 0),
                    lambda: c_vec.c_avx512_vpcompressd_8_i32(pa_ptr32, thresh, po_ptr32, n),
                    args.warmup,
                    args.iters,
                )
                assert w_rt_p == w_c8 and w_c8_p == w_c8

                # Post-timing SHA-256 verification on cached Rattle output buffer (op 22)
                w_dump, out_dump = worker.dump_cached(22, n, 4)
                assert w_dump == w_c8 and sha256_hex(out_dump) == ref_hash

                ms_c16, _ = bench_single(lambda: c_vec.c_avx512_vpcompressd_16_i32(pa_ptr32, thresh, po_ptr32, n), args.warmup, args.iters)
                ms_cscal, _ = bench_single(lambda: c_novec.c_scalar_filter_i32(pa_ptr32, thresh, po_ptr32, n), args.warmup, args.iters)
                ms_pa, _ = bench_single(lambda: pc.filter(pa_a32, pc.greater(pa_a32, thresh)), args.warmup, args.iters)
                ms_dk = None
                if HAS_DUCKDB:
                    ms_dk, _ = bench_single(lambda: con.sql(f"SELECT a FROM t32 WHERE a > {thresh}").to_arrow_table(), args.warmup, args.iters)

                s_rt = summarize(ms_rt, n)
                s_c8 = summarize(ms_c8, n)
                s_c16 = summarize(ms_c16, n)
                s_cscal = summarize(ms_cscal, n)
                s_pa = summarize(ms_pa, n)
                s_dk = summarize(ms_dk, n) if ms_dk else None

                ratio_vs_c8 = round(s_rt["median_ms"] / s_c8["median_ms"], 3)
                ratio_vs_c16 = round(s_rt["median_ms"] / s_c16["median_ms"], 3)
                results["i32"][label] = {
                    "thresh": thresh,
                    "matched": int(w_c8),
                    "actual_sel_pct": round(100.0 * w_c8 / n, 3),
                    "sha256": ref_hash,
                    "sha256_verified_all_engines": True,
                    "rattle_vs_c_avx512_8lane_ratio": ratio_vs_c8,
                    "rattle_vs_c_avx512_16lane_ratio": ratio_vs_c16,
                    "variants": {
                        "rattle_avx512_vpcompressd_8lane": s_rt,
                        "c_avx512_vpcompressd_8lane": s_c8,
                        "c_avx512_vpcompressd_16lane": s_c16,
                        "c_scalar_novec": s_cscal,
                        "pyarrow": s_pa,
                        "duckdb_1t": s_dk,
                    },
                }
                print(
                    f"  {label:5s} (sel={100*w_c8/n:5.2f}%, sha={ref_hash[:12]}): "
                    f"Rattle8={s_rt['median_ms']:.3f}ms ({s_rt['mrows_per_s']:.0f} M/s) | "
                    f"C8={s_c8['median_ms']:.3f}ms | C16={s_c16['median_ms']:.3f}ms | "
                    f"ratio8={ratio_vs_c8:.2f}x | C_scal={s_cscal['median_ms']:.3f}ms | "
                    f"PyArrow={s_pa['median_ms']:.3f}ms | DuckDB={s_dk['median_ms'] if s_dk else -1:.3f}ms"
                )
        finally:
            worker.close()

    out_json = RESULTS_DIR / "g2b_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
