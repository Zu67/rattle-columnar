#!/usr/bin/env python3
"""Milestone G2-B Pillar 5 Benchmark Suite (Revised for F-047, F-048, F-050):
Compares formally verified branchless AVX-512 rattle_simd_compress (vpcompressq / vpcompressd)
batch Filter against:
  - Hand-tuned GCC -O3 -march=native C AVX-512 branchless & branchy (8-lane i64, 8-lane & 16-lane i32)
  - C scalar branchless & branchy (-O3 -march=native -fno-tree-vectorize)
  - PyArrow (pyarrow.compute.filter)
  - DuckDB (1-thread)

Rigor invariants (Pillar 5):
  - Pre-loaded in-memory buffers (no file I/O or marshaling inside timed loops)
  - Rotated/alternated execution order across ALL engines under one clock
  - Outside-timing ordered SHA-256 verification of compacted outputs across ALL engines
    (including post-timing cached-buffer SHA-256 check on the Rattle worker)
  - Zero forbidden tokens audit + objdump -d disassembly audit on compress_worker and C scalar branchless
  - Binary SHA-256 provenance (worker_sha256, c_baseline_sha256, c_baseline_novec_sha256)
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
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


def sha256_hex(buf) -> str:
    return hashlib.sha256(buf).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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

    # Verify branchless hot loops: at every call site (whether outlined or inlined into main),
    # there is no conditional jump between v_cmp_lt_* and v_compress_*.
    branchless_hot_loops = {}
    for label, cmp_sym, comp_sym in [
        ("i64", "rattle_simd_lib::v_cmp_lt_i64", "rattle_simd_compress::v_compress_i64"),
        ("i32", "rattle_simd_lib::v_cmp_lt_i32", "rattle_simd_compress::v_compress_i32"),
    ]:
        segs = re.findall(
            rf"call\s+[0-9a-f]+\s+<{re.escape(cmp_sym)}>([\s\S]*?)call\s+[0-9a-f]+\s+<{re.escape(comp_sym)}>",
            dis,
        )
        assert len(segs) >= 1, f"Could not find {cmp_sym} -> {comp_sym} call sequence in disassembly"
        for seg in segs:
            jumps_between = re.findall(r"\b(je|jne|jz|jnz|jg|jge|jl|jle|ja|jae|jb|jbe)\b", seg)
            assert len(jumps_between) == 0, f"Found unexpected branch between {cmp_sym} and {comp_sym}: {jumps_between}"
        branchless_hot_loops[label] = {"call_sites_checked": len(segs), "branches_between_cmp_and_compress": 0}
    counts["branchless_hot_loops"] = branchless_hot_loops
    return counts


def audit_c_scalar_branchless(so_novec: Path) -> dict:
    audit = {}
    for fn in ["c_scalar_branchless_i64", "c_scalar_branchless_i32"]:
        dis = subprocess.run(
            ["objdump", "-d", f"--disassemble={fn}", str(so_novec)],
            capture_output=True, text=True, check=True,
        ).stdout
        has_simd = bool(re.search(r"\b(zmm|ymm|xmm|vpcompress|vpcmp)\w*", dis))
        has_setcc = bool(re.search(r"\bset(g|l|ge|le)\b", dis))
        # Expect only 1 entry-guard jump (n==0) and 1 loop back-edge jump (jne)
        cond_jumps = re.findall(r"\b(je|jne|jg|jge|jl|jle|ja|jae|jb|jbe)\b", dis)
        assert not has_simd, f"{fn} unexpectedly vectorized!"
        assert has_setcc, f"{fn} missing branchless setcc instruction!"
        assert len(cond_jumps) <= 2, f"{fn} has extra conditional branches: {cond_jumps}"
        audit[fn] = {"scalar_only": not has_simd, "branchless_setcc": has_setcc, "cond_jumps": cond_jumps}
    return audit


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


def bench_rotated(engines: list[tuple[str, object]], warmup: int, iters: int) -> tuple[dict[str, list[float]], dict[str, object]]:
    """Run all engines in rotated + alternated direction order under one clock."""
    names = [name for name, _ in engines]
    fn_map = dict(engines)
    for _ in range(warmup):
        for name in names:
            fn_map[name]()
    samples = {name: [] for name in names}
    last_res = {}
    k = len(names)
    for idx in range(iters):
        shift = idx % k
        order = names[shift:] + names[:shift]
        if idx % 2 == 1:
            order = list(reversed(order))
        for name in order:
            t0 = time.perf_counter()
            res = fn_map[name]()
            samples[name].append((time.perf_counter() - t0) * 1e3)
            last_res[name] = res
    return samples, last_res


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
    ap.add_argument("--work-dir", default=None, help="Build/verification directory (default: unique temp dir cleaned up on exit)")
    ap.add_argument("--out", default=str(RESULTS_DIR / "g2b_results.json"), help="Output JSON path")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=15)
    args = ap.parse_args()

    auto_work_dir = args.work_dir is None
    work_dir = Path(tempfile.mkdtemp(prefix="rattle-g2b-work-")) if auto_work_dir else Path(args.work_dir)
    try:
        _run_benchmark(args, work_dir)
    finally:
        if auto_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


def _run_benchmark(args: argparse.Namespace, work_dir: Path) -> None:
    trust_audit = audit_zero_escape_hatches()
    worker_bin, verify_timings = build_and_verify_worker(work_dir)
    worker_sha256 = sha256_file(worker_bin)
    objdump_counts = audit_objdump(worker_bin)
    print("Verification OK:", json.dumps(verify_timings["compress_worker"]))
    print("worker_sha256:", worker_sha256)
    print("objdump -d audit OK:", json.dumps(objdump_counts))

    gcc_ver = subprocess.run(["gcc", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    cpu_model = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break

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
        c_src_path = HERE / "c_compress_baseline.c"
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so_vec), str(c_src_path)], check=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-fno-tree-vectorize", "-shared", "-fPIC", "-o", str(so_novec), str(c_src_path)], check=True)

        c_baseline_sha256 = sha256_file(so_vec)
        c_baseline_novec_sha256 = sha256_file(so_novec)
        c_baseline_src_sha256 = sha256_file(c_src_path)
        c_scalar_audit = audit_c_scalar_branchless(so_novec)
        print("c_baseline_sha256:", c_baseline_sha256)
        print("C scalar branchless audit OK:", json.dumps(c_scalar_audit))

        results = {
            "meta": {
                "n_rows": args.n,
                "warmup": args.warmup,
                "iters": args.iters,
                "sampling_protocol": "rotated_alternated_all_engines",
                "cpu_model": cpu_model,
                "platform": platform.platform(),
                "gcc_version": gcc_ver,
                "pyarrow_version": pa.__version__,
                "duckdb_version": duckdb.__version__ if HAS_DUCKDB else None,
                "processor": PROC,
                "worker_sha256": worker_sha256,
                "c_baseline_sha256": c_baseline_sha256,
                "c_baseline_novec_sha256": c_baseline_novec_sha256,
                "c_baseline_src_sha256": c_baseline_src_sha256,
                "trust_audit": trust_audit,
                "verify_timings": verify_timings,
                "objdump_counts": objdump_counts,
                "c_scalar_branchless_audit": c_scalar_audit,
            },
            "i64": {},
            "i32": {},
        }

        c_vec = ctypes.CDLL(str(so_vec))
        c_novec = ctypes.CDLL(str(so_novec))
        vp, sz, i64_t, i32_t, u64_t = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_int32, ctypes.c_uint64

        c_vec.gen_pcg64_i64.argtypes = [vp, sz, u64_t]
        c_vec.gen_pcg64_i32.argtypes = [vp, sz, u64_t]

        for fn_name in ["c_avx512_branchless_i64", "c_avx512_branchy_i64"]:
            getattr(c_vec, fn_name).argtypes = [vp, i64_t, vp, sz]
            getattr(c_vec, fn_name).restype = sz
        for fn_name in ["c_scalar_branchless_i64", "c_scalar_branchy_i64"]:
            getattr(c_novec, fn_name).argtypes = [vp, i64_t, vp, sz]
            getattr(c_novec, fn_name).restype = sz

        for fn_name in [
            "c_avx512_branchless_i32_8", "c_avx512_branchy_i32_8",
            "c_avx512_branchless_i32_16", "c_avx512_branchy_i32_16",
        ]:
            getattr(c_vec, fn_name).argtypes = [vp, i32_t, vp, sz]
            getattr(c_vec, fn_name).restype = sz
        for fn_name in ["c_scalar_branchless_i32", "c_scalar_branchy_i32"]:
            getattr(c_novec, fn_name).argtypes = [vp, i32_t, vp, sz]
            getattr(c_novec, fn_name).restype = sz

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
            print("\n=== i64 Batch Filter (N = 1,000,000, a[i] > thresh, rotated all-engine order) ===")
            pa_ptr64 = ctypes.addressof(a64)
            po_ptr64 = ctypes.addressof(out64)
            for label, thresh in selectivities:
                thresh_u64 = struct.unpack("<Q", struct.pack("<q", thresh))[0]

                # 1. Outside-timing exact match count + ordered SHA-256 across EVERY engine
                w_ref = c_vec.c_avx512_branchless_i64(pa_ptr64, thresh, po_ptr64, n)
                ref_hash = sha256_hex(memoryview(out64).cast("B")[: w_ref * 8])

                for cname, cfn in [
                    ("c_avx512_branchy_i64", c_vec.c_avx512_branchy_i64),
                    ("c_scalar_branchless_i64", c_novec.c_scalar_branchless_i64),
                    ("c_scalar_branchy_i64", c_novec.c_scalar_branchy_i64),
                ]:
                    wc = cfn(pa_ptr64, thresh, po_ptr64, n)
                    assert wc == w_ref and sha256_hex(memoryview(out64).cast("B")[: wc * 8]) == ref_hash, f"{cname} SHA mismatch on {label}"

                w_rt, out_rt = worker.load_and_run(1, raw_a64, n, 8, thresh_u64)
                assert w_rt == w_ref and sha256_hex(out_rt) == ref_hash, f"Rattle i64 SHA mismatch on {label}"

                # Cross-mode guard check: cached_mode is 1 (i64), so op 12 (i32) must reject!
                assert worker.call(12, n, 0) == 0xFFFF_FFFF_FFFF_FFFF, "Cross-mode op 12 must fail when cached_mode==1"

                pa_res = pc.filter(pa_a64, pc.greater(pa_a64, thresh))
                assert len(pa_res) == w_ref and sha256_hex(arrow_raw_bytes(pa_res, 8)) == ref_hash

                if HAS_DUCKDB:
                    dk_res = con.sql(f"SELECT a FROM t64 WHERE a > {thresh}").to_arrow_table()["a"].combine_chunks()
                    assert len(dk_res) == w_ref and sha256_hex(arrow_raw_bytes(dk_res, 8)) == ref_hash

                # 2. Rotated + alternated timing across ALL engines under one clock
                engines_i64 = [
                    ("rattle_avx512_branchless_i64", lambda: worker.call(11, n, 0)),
                    ("c_avx512_branchless_i64", lambda: c_vec.c_avx512_branchless_i64(pa_ptr64, thresh, po_ptr64, n)),
                    ("c_avx512_branchy_i64", lambda: c_vec.c_avx512_branchy_i64(pa_ptr64, thresh, po_ptr64, n)),
                    ("c_scalar_branchless_i64", lambda: c_novec.c_scalar_branchless_i64(pa_ptr64, thresh, po_ptr64, n)),
                    ("c_scalar_branchy_i64", lambda: c_novec.c_scalar_branchy_i64(pa_ptr64, thresh, po_ptr64, n)),
                    ("pyarrow", lambda: pc.filter(pa_a64, pc.greater(pa_a64, thresh))),
                ]
                if HAS_DUCKDB:
                    engines_i64.append(
                        ("duckdb_1t", lambda: con.sql(f"SELECT a FROM t64 WHERE a > {thresh}").to_arrow_table())
                    )

                samples, last_res = bench_rotated(engines_i64, args.warmup, args.iters)
                for k_cnt in [
                    "rattle_avx512_branchless_i64",
                    "c_avx512_branchless_i64",
                    "c_avx512_branchy_i64",
                    "c_scalar_branchless_i64",
                    "c_scalar_branchy_i64",
                ]:
                    assert last_res[k_cnt] == w_ref, f"Post-timing count mismatch on {k_cnt}"

                # Post-timing SHA-256 verification on cached Rattle output buffer (op 21)
                w_dump, out_dump = worker.dump_cached(21, n, 8)
                assert w_dump == w_ref and sha256_hex(out_dump) == ref_hash

                variants = {name: summarize(samples[name], n) for name, _ in engines_i64}
                rt_med = variants["rattle_avx512_branchless_i64"]["median_ms"]
                strongest_c_avx512 = min(
                    variants["c_avx512_branchless_i64"]["median_ms"],
                    variants["c_avx512_branchy_i64"]["median_ms"],
                )
                strongest_c_scalar = min(
                    variants["c_scalar_branchless_i64"]["median_ms"],
                    variants["c_scalar_branchy_i64"]["median_ms"],
                )
                ratios = {
                    "rattle_vs_strongest_c_avx512": round(rt_med / strongest_c_avx512, 3),
                    "rattle_vs_c_avx512_branchless": round(rt_med / variants["c_avx512_branchless_i64"]["median_ms"], 3),
                    "rattle_vs_c_avx512_branchy": round(rt_med / variants["c_avx512_branchy_i64"]["median_ms"], 3),
                    "rattle_vs_strongest_c_scalar": round(rt_med / strongest_c_scalar, 3),
                    "rattle_vs_c_scalar_branchless": round(rt_med / variants["c_scalar_branchless_i64"]["median_ms"], 3),
                    "rattle_vs_pyarrow": round(rt_med / variants["pyarrow"]["median_ms"], 3),
                    "rattle_vs_duckdb_1t": round(rt_med / variants["duckdb_1t"]["median_ms"], 3) if HAS_DUCKDB else None,
                }
                results["i64"][label] = {
                    "thresh": thresh,
                    "matched": int(w_ref),
                    "actual_sel_pct": round(100.0 * w_ref / n, 3),
                    "sha256": ref_hash,
                    "sha256_verified_all_engines": True,
                    "strongest_c_avx512_ms": round(strongest_c_avx512, 4),
                    "strongest_c_scalar_ms": round(strongest_c_scalar, 4),
                    "ratios": ratios,
                    "variants": variants,
                }
                print(
                    f"  {label:5s} (sel={100*w_ref/n:5.2f}%, sha={ref_hash[:12]}): "
                    f"Rattle={rt_med:.3f}ms ({variants['rattle_avx512_branchless_i64']['mrows_per_s']:.0f} M/s) | "
                    f"C512_BL={variants['c_avx512_branchless_i64']['median_ms']:.3f}ms | "
                    f"C512_BR={variants['c_avx512_branchy_i64']['median_ms']:.3f}ms | "
                    f"vs_bestC512={ratios['rattle_vs_strongest_c_avx512']:.2f}x | "
                    f"Csc_BL={variants['c_scalar_branchless_i64']['median_ms']:.3f}ms | "
                    f"Csc_BR={variants['c_scalar_branchy_i64']['median_ms']:.3f}ms | "
                    f"PyArrow={variants['pyarrow']['median_ms']:.3f}ms | "
                    f"DuckDB={variants['duckdb_1t']['median_ms'] if HAS_DUCKDB else -1:.3f}ms"
                )

            # ==================== i32 BENCHMARK ====================
            print("\n=== i32 Batch Filter (N = 1,000,000, a[i] > thresh, rotated all-engine order) ===")
            pa_ptr32 = ctypes.addressof(a32)
            po_ptr32 = ctypes.addressof(out32)
            for label, thresh in selectivities:
                thresh_u64 = struct.unpack("<I", struct.pack("<i", thresh))[0]

                w_ref = c_vec.c_avx512_branchless_i32_8(pa_ptr32, thresh, po_ptr32, n)
                ref_hash = sha256_hex(memoryview(out32).cast("B")[: w_ref * 4])

                for cname, cfn in [
                    ("c_avx512_branchy_i32_8", c_vec.c_avx512_branchy_i32_8),
                    ("c_avx512_branchless_i32_16", c_vec.c_avx512_branchless_i32_16),
                    ("c_avx512_branchy_i32_16", c_vec.c_avx512_branchy_i32_16),
                    ("c_scalar_branchless_i32", c_novec.c_scalar_branchless_i32),
                    ("c_scalar_branchy_i32", c_novec.c_scalar_branchy_i32),
                ]:
                    wc = cfn(pa_ptr32, thresh, po_ptr32, n)
                    assert wc == w_ref and sha256_hex(memoryview(out32).cast("B")[: wc * 4]) == ref_hash, f"{cname} SHA mismatch on {label}"

                w_rt, out_rt = worker.load_and_run(2, raw_a32, n, 4, thresh_u64)
                assert w_rt == w_ref and sha256_hex(out_rt) == ref_hash, f"Rattle i32 SHA mismatch on {label}"

                # Cross-mode guard check: cached_mode is 2 (i32), so op 11 (i64) must reject!
                assert worker.call(11, n, 0) == 0xFFFF_FFFF_FFFF_FFFF, "Cross-mode op 11 must fail when cached_mode==2"

                pa_res = pc.filter(pa_a32, pc.greater(pa_a32, thresh))
                assert len(pa_res) == w_ref and sha256_hex(arrow_raw_bytes(pa_res, 4)) == ref_hash

                if HAS_DUCKDB:
                    dk_res = con.sql(f"SELECT a FROM t32 WHERE a > {thresh}").to_arrow_table()["a"].combine_chunks()
                    assert len(dk_res) == w_ref and sha256_hex(arrow_raw_bytes(dk_res, 4)) == ref_hash

                engines_i32 = [
                    ("rattle_avx512_branchless_i32_8", lambda: worker.call(12, n, 0)),
                    ("c_avx512_branchless_i32_8", lambda: c_vec.c_avx512_branchless_i32_8(pa_ptr32, thresh, po_ptr32, n)),
                    ("c_avx512_branchy_i32_8", lambda: c_vec.c_avx512_branchy_i32_8(pa_ptr32, thresh, po_ptr32, n)),
                    ("c_avx512_branchless_i32_16", lambda: c_vec.c_avx512_branchless_i32_16(pa_ptr32, thresh, po_ptr32, n)),
                    ("c_avx512_branchy_i32_16", lambda: c_vec.c_avx512_branchy_i32_16(pa_ptr32, thresh, po_ptr32, n)),
                    ("c_scalar_branchless_i32", lambda: c_novec.c_scalar_branchless_i32(pa_ptr32, thresh, po_ptr32, n)),
                    ("c_scalar_branchy_i32", lambda: c_novec.c_scalar_branchy_i32(pa_ptr32, thresh, po_ptr32, n)),
                    ("pyarrow", lambda: pc.filter(pa_a32, pc.greater(pa_a32, thresh))),
                ]
                if HAS_DUCKDB:
                    engines_i32.append(
                        ("duckdb_1t", lambda: con.sql(f"SELECT a FROM t32 WHERE a > {thresh}").to_arrow_table())
                    )

                samples, last_res = bench_rotated(engines_i32, args.warmup, args.iters)
                for k_cnt in [
                    "rattle_avx512_branchless_i32_8",
                    "c_avx512_branchless_i32_8",
                    "c_avx512_branchy_i32_8",
                    "c_avx512_branchless_i32_16",
                    "c_avx512_branchy_i32_16",
                    "c_scalar_branchless_i32",
                    "c_scalar_branchy_i32",
                ]:
                    assert last_res[k_cnt] == w_ref, f"Post-timing count mismatch on {k_cnt}"

                # Post-timing SHA-256 verification on cached Rattle output buffer (op 22)
                w_dump, out_dump = worker.dump_cached(22, n, 4)
                assert w_dump == w_ref and sha256_hex(out_dump) == ref_hash

                variants = {name: summarize(samples[name], n) for name, _ in engines_i32}
                rt_med = variants["rattle_avx512_branchless_i32_8"]["median_ms"]
                strongest_c8 = min(
                    variants["c_avx512_branchless_i32_8"]["median_ms"],
                    variants["c_avx512_branchy_i32_8"]["median_ms"],
                )
                strongest_c16 = min(
                    variants["c_avx512_branchless_i32_16"]["median_ms"],
                    variants["c_avx512_branchy_i32_16"]["median_ms"],
                )
                strongest_c_scalar = min(
                    variants["c_scalar_branchless_i32"]["median_ms"],
                    variants["c_scalar_branchy_i32"]["median_ms"],
                )
                ratios = {
                    "rattle_vs_strongest_c_avx512_8lane": round(rt_med / strongest_c8, 3),
                    "rattle_vs_c_avx512_branchless_8lane": round(rt_med / variants["c_avx512_branchless_i32_8"]["median_ms"], 3),
                    "rattle_vs_strongest_c_avx512_16lane": round(rt_med / strongest_c16, 3),
                    "rattle_vs_c_avx512_branchless_16lane": round(rt_med / variants["c_avx512_branchless_i32_16"]["median_ms"], 3),
                    "rattle_vs_strongest_c_scalar": round(rt_med / strongest_c_scalar, 3),
                    "rattle_vs_c_scalar_branchless": round(rt_med / variants["c_scalar_branchless_i32"]["median_ms"], 3),
                    "rattle_vs_pyarrow": round(rt_med / variants["pyarrow"]["median_ms"], 3),
                    "rattle_vs_duckdb_1t": round(rt_med / variants["duckdb_1t"]["median_ms"], 3) if HAS_DUCKDB else None,
                }
                results["i32"][label] = {
                    "thresh": thresh,
                    "matched": int(w_ref),
                    "actual_sel_pct": round(100.0 * w_ref / n, 3),
                    "sha256": ref_hash,
                    "sha256_verified_all_engines": True,
                    "strongest_c_avx512_8lane_ms": round(strongest_c8, 4),
                    "strongest_c_avx512_16lane_ms": round(strongest_c16, 4),
                    "strongest_c_scalar_ms": round(strongest_c_scalar, 4),
                    "ratios": ratios,
                    "variants": variants,
                }
                print(
                    f"  {label:5s} (sel={100*w_ref/n:5.2f}%, sha={ref_hash[:12]}): "
                    f"Rattle8={rt_med:.3f}ms ({variants['rattle_avx512_branchless_i32_8']['mrows_per_s']:.0f} M/s) | "
                    f"C8_BL={variants['c_avx512_branchless_i32_8']['median_ms']:.3f}ms | "
                    f"C8_BR={variants['c_avx512_branchy_i32_8']['median_ms']:.3f}ms | "
                    f"C16_BL={variants['c_avx512_branchless_i32_16']['median_ms']:.3f}ms | "
                    f"C16_BR={variants['c_avx512_branchy_i32_16']['median_ms']:.3f}ms | "
                    f"vs_bestC8={ratios['rattle_vs_strongest_c_avx512_8lane']:.2f}x | "
                    f"vs_bestC16={ratios['rattle_vs_strongest_c_avx512_16lane']:.2f}x | "
                    f"Csc_BL={variants['c_scalar_branchless_i32']['median_ms']:.3f}ms | "
                    f"PyArrow={variants['pyarrow']['median_ms']:.3f}ms | "
                    f"DuckDB={variants['duckdb_1t']['median_ms'] if HAS_DUCKDB else -1:.3f}ms"
                )
        finally:
            worker.close()

    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
