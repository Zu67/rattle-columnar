#!/usr/bin/env python3
"""
Controlled AVX-512 Performance Gap Study Benchmark & Disassembly Attribution Harness.

Usage:
  python3 rattle_simd_perf/bench/bench_perf_gap.py --iters 15 --warmup 3 --out /tmp/perf_gap.json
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

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "phase2"))
import rattle_driver as d


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class MemfdPerfWorker:
    """Persistent perf_worker sharing one inherited memfd for data load and output verification."""

    def __init__(self, binary_path: Path, max_bytes: int):
        self.fd = os.memfd_create("rattle_perf_ipc", 0)
        os.ftruncate(self.fd, max_bytes)
        os.set_inheritable(self.fd, True)
        self.proc = subprocess.Popen(
            [str(binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=(self.fd,),
            bufsize=0,
        )

    def _rpc(self, op: int, n: int, aux: int = 0) -> int:
        op_fd = ((self.fd & 0xFFFFFFFF) << 32) | (op & 0xFFFFFFFF)
        hdr = struct.pack("<QQQ", op_fd, n, aux & 0xFFFFFFFFFFFFFFFF)
        self.proc.stdin.write(hdr)
        self.proc.stdin.flush()
        resp = self.proc.stdout.read(8)
        if len(resp) != 8:
            raise RuntimeError(f"Worker closed pipe on op={op}")
        val = struct.unpack("<Q", resp)[0]
        if val == 0xFFFFFFFFFFFFFFFF:
            raise RuntimeError(f"Worker returned error sentinel on op={op}")
        return val

    def load(self, dtype: str, arr: np.ndarray, thresh: int):
        raw = arr.tobytes()
        os.pwrite(self.fd, raw, 0)
        op = 1 if dtype == "i64" else 2
        aux = thresh & 0xFFFFFFFFFFFFFFFF if dtype == "i64" else thresh & 0xFFFFFFFF
        self._rpc(op, len(arr), aux)

    def run_op(self, op: int, n: int) -> int:
        return self._rpc(op, n, 0)

    def dump_output(self, dtype: str, n: int) -> bytes:
        op = 21 if dtype == "i64" else 22
        elem = 8 if dtype == "i64" else 4
        w = self._rpc(op, n, 0)
        if w == 0:
            return b""
        return os.pread(self.fd, w * elem, n * elem)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        os.close(self.fd)


def disassemble_symbol(binary: Path, sym_substr: str) -> str:
    p = subprocess.run(["objdump", "-d", str(binary)], capture_output=True, text=True, check=True)
    lines = p.stdout.splitlines()
    out = []
    in_fn = False
    for line in lines:
        if re.match(r"^[0-9a-f]+ <.*>:$", line):
            in_fn = sym_substr in line
            if in_fn:
                out.append(line)
        elif in_fn:
            out.append(line)
    return "\n".join(out)


def analyze_disasm(asm_text: str) -> dict:
    insns = [l for l in asm_text.splitlines() if re.match(r"^\s+[0-9a-f]+:\s+", l)]
    loop_insns = insns
    addrs = []
    for l in insns:
        m = re.match(r"^\s+([0-9a-f]+):", l)
        addrs.append(int(m.group(1), 16) if m else 0)
    best_loop = None
    for idx, l in enumerate(insns):
        m = re.search(r"\b(jb|jne|jbe|jl|jae|jnb|jg)\s+([0-9a-f]+)\b", l)
        if m:
            target = int(m.group(2), 16)
            if target <= addrs[idx]:
                for s_idx, a in enumerate(addrs):
                    if a == target:
                        cand = insns[s_idx : idx + 1]
                        body = "\n".join(cand)
                        score = len(re.findall(r"\bvpcmp|\bvpcompress|\bcall\b", body))
                        best_score = len(re.findall(r"\bvpcmp|\bvpcompress|\bcall\b", "\n".join(best_loop))) if best_loop else -1
                        if score > best_score or (score == best_score and best_loop is not None and len(cand) > len(best_loop)):
                            best_loop = cand
                        break
    if best_loop is not None:
        loop_insns = best_loop
    loop_text = "\n".join(loop_insns)
    calls = len(re.findall(r"\bcall\b", loop_text))
    stack_ops = len(re.findall(r"\(%rsp\)", loop_text))
    bcast_in_loop = len(re.findall(r"\bvpbroadcast[qd]\b", loop_text))
    bcast_total = len(re.findall(r"\bvpbroadcast[qd]\b", asm_text))
    vzeroupper_in_loop = len(re.findall(r"\bvzeroupper\b", loop_text))
    branches_in_loop = len(re.findall(r"\b(je|jne|jb|jbe|ja|jae|jl|jle|jg|jge|js|jns|jz|jnz)\b", loop_text))
    uses_zmm = "%zmm" in loop_text
    uses_ymm = "%ymm" in loop_text and not uses_zmm
    mem_compress = bool(re.search(r"vpcompress[qd]\s+%[yz]mm\d+,\s*[^%]*\(", loop_text))
    reg_compress = bool(re.search(r"vpcompress[qd]\s+%[yz]mm\d+,\s*%[yz]mm\d+", loop_text))
    return {
        "total_fn_insns": len(insns),
        "hot_loop_insns": len(loop_insns),
        "calls_in_loop": calls,
        "stack_ops_in_loop": stack_ops,
        "vpbroadcast_in_loop": bcast_in_loop,
        "vpbroadcast_hoisted": bcast_total > 0 and bcast_in_loop == 0,
        "vzeroupper_in_loop": vzeroupper_in_loop,
        "branches_in_loop": branches_in_loop,
        "uses_zmm": uses_zmm,
        "uses_ymm_only": uses_ymm,
        "mem_dest_vpcompress": mem_compress,
        "reg_dest_vpcompress": reg_compress,
    }


def check_scalar_only(so_path: Path) -> bool:
    for fn in ("c_scalar_branchless_i64", "c_scalar_branchless_i32"):
        asm = disassemble_symbol(so_path, f"<{fn}>")
        if re.search(r"%[xyz]mm\d+|\bvp|\bvmov|\bmovdqu|\bmovdqa", asm):
            return False
    return True


def build_all(work: Path) -> dict:
    lib_simd = d.verify_library(
        crate_name="rattle_simd_lib",
        root_rt=str(REPO / "rattle_simd_lib/src/lib.rt"),
        out_dir=str(work / "simd_lib"),
        specs=[("Lib.antt", str(REPO / "rattle_simd_lib/specs/Lib.antt"))],
        proofs=[("Lib.antt", str(REPO / "rattle_simd_lib/proofs/Lib.antt"))],
        processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        threads=8,
    )
    lib_cmp = d.verify_library(
        crate_name="rattle_simd_compress",
        root_rt=str(REPO / "rattle_simd_compress/src/lib.rt"),
        out_dir=str(work / "simd_cmp"),
        specs=[("Lib.antt", str(REPO / "rattle_simd_compress/specs/Lib.antt"))],
        proofs=[("Lib.antt", str(REPO / "rattle_simd_compress/proofs/Lib.antt"))],
        processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        threads=8,
    )
    lib_perf = d.verify_library(
        crate_name="rattle_simd_perf",
        root_rt=str(REPO / "rattle_simd_perf/src/lib.rt"),
        out_dir=str(work / "simd_perf"),
        specs=[("Lib.antt", str(REPO / "rattle_simd_perf/specs/Lib.antt"))],
        proofs=[
            ("Invariants.antt", str(REPO / "rattle_simd_perf/proofs/Invariants.antt")),
            ("Lib.antt", str(REPO / "rattle_simd_perf/proofs/Lib.antt")),
        ],
        processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        threads=8,
    )
    w_dir = REPO / "rattle_simd_perf/bench/worker"
    worker_res = d.verify_and_build_binary(
        crate_name="perf_worker",
        root_rt=str(w_dir / "src/main.rt"),
        out_dir=str(work / "worker"),
        specs=[("Lib.antt", str(w_dir / "specs/Lib.antt"))],
        proofs=[
            ("Invariants.antt", str(w_dir / "proofs/Invariants.antt")),
            ("Lib.antt", str(w_dir / "proofs/Lib.antt")),
        ],
        deps=[lib_simd, lib_cmp, lib_perf],
        processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        threads=8,
    )

    b_dir = REPO / "rattle_simd_perf/bench"
    so_avx = work / "libc_perf_avx512.so"
    so_sca = work / "libc_perf_scalar.so"
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(b_dir / "c_perf_baselines.c"), "-o", str(so_avx)],
        check=True,
    )
    subprocess.run(
        [
            "gcc", "-O3", "-march=native", "-fno-tree-vectorize", "-fno-tree-slp-vectorize",
            "-shared", "-fPIC", str(b_dir / "c_perf_scalar.c"), "-o", str(so_sca),
        ],
        check=True,
    )
    scalar_only = check_scalar_only(so_sca)
    if not scalar_only:
        raise RuntimeError("Scalar C baseline was auto-vectorized! Aborting.")

    worker_bin = Path(worker_res["binary"])
    return {
        "worker_bin": worker_bin,
        "so_avx": so_avx,
        "so_sca": so_sca,
        "scalar_only": scalar_only,
        "timings": {
            "rattle_simd_lib": lib_simd["timings"],
            "rattle_simd_compress": lib_cmp["timings"],
            "rattle_simd_perf": lib_perf["timings"],
            "perf_worker": worker_res["timings"],
        },
        "sha256": {
            "perf_worker": sha256_file(worker_bin),
            "libc_perf_avx512.so": sha256_file(so_avx),
            "libc_perf_scalar.so": sha256_file(so_sca),
        },
    }


def make_data(dtype: str, n: int, selectivity: float, seed: int = 20261220):
    rng = np.random.default_rng(seed)
    np_dt = np.int64 if dtype == "i64" else np.int32
    arr = rng.integers(0, 1_000_000, size=n, dtype=np_dt)
    thresh = int(round((1.0 - selectivity) * 1_000_000)) - 1
    expected = arr[arr > thresh]
    return arr, thresh, expected


def run_benchmark(args):
    work = Path(tempfile.mkdtemp(prefix="rattle-perf-work-"))
    try:
        built = build_all(work)
        worker_bin = built["worker_bin"]
        so_avx = built["so_avx"]
        so_sca = built["so_sca"]

        lib_avx = ctypes.CDLL(str(so_avx))
        lib_sca = ctypes.CDLL(str(so_sca))

        i64_p = ctypes.POINTER(ctypes.c_int64)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        for fn in ("c_avx512_branchless_i64", "c_avx512_branchless_unroll2_i64", "c_avx512_branchless_unroll4_i64"):
            f = getattr(lib_avx, fn)
            f.argtypes = [i64_p, ctypes.c_int64, i64_p, ctypes.c_size_t]
            f.restype = ctypes.c_size_t
        for fn in ("c_avx512_branchless_i32_8", "c_avx512_branchless_i32_16", "c_avx512_branchless_unroll2_i32_16"):
            f = getattr(lib_avx, fn)
            f.argtypes = [i32_p, ctypes.c_int32, i32_p, ctypes.c_size_t]
            f.restype = ctypes.c_size_t
        lib_sca.c_scalar_branchless_i64.argtypes = [i64_p, ctypes.c_int64, i64_p, ctypes.c_size_t]
        lib_sca.c_scalar_branchless_i64.restype = ctypes.c_size_t
        lib_sca.c_scalar_branchless_i32.argtypes = [i32_p, ctypes.c_int32, i32_p, ctypes.c_size_t]
        lib_sca.c_scalar_branchless_i32.restype = ctypes.c_size_t

        disasm = {}
        # F-068 note: LLVM -O3 inlines filter_l0_i64 / filter_l0_i32 into main in
        # perf_worker, so no standalone L0 symbol exists here and
        # disassembly.rattle_l0_{i64,i32} below is left empty/zeroed. The L0 counts quoted
        # in PERF_GAP_STUDY.md (~39 insns / 8 rows, 2 calls, 5 stack ops, 2 vzeroupper)
        # come from the standalone G2-B compress_worker binary (5fde5f8).
        rattle_syms = {
            "rattle_l0_i64": "filter_l0_i64",
            "rattle_l1_tile8_i64": "v_filter_gt_tile8_i64",
            "rattle_l2_nobcast_i64": "v_filter_gt_loop_nobcast_i64",
            "rattle_l3_loop_i64": "v_filter_gt_loop_i64",
            "rattle_l4_u2_i64": "v_filter_gt_loop_u2_i64",
            "rattle_l4_u4_i64": "v_filter_gt_loop_u4_i64",
            "rattle_l0_i32": "filter_l0_i32",
            "rattle_l1_tile8_i32": "v_filter_gt_tile8_i32",
            "rattle_l2_nobcast_i32_8": "v_filter_gt_loop_nobcast_i32_8",
            "rattle_l3_loop_i32_8": "v_filter_gt_loop_i32_8",
            "rattle_l4_loop_i32_16": "v_filter_gt_loop_i32_16",
            "rattle_l4_u2_i32_16": "v_filter_gt_loop_u2_i32_16",
        }
        for k, sym in rattle_syms.items():
            asm = disassemble_symbol(worker_bin, f"{sym}::asm-code")
            if not asm:
                asm = disassemble_symbol(worker_bin, f"{sym}>:")
            if not asm:
                asm = disassemble_symbol(worker_bin, sym)
            disasm[k] = analyze_disasm(asm)

        for fn in (
            "c_avx512_branchless_i64",
            "c_avx512_branchless_unroll2_i64",
            "c_avx512_branchless_unroll4_i64",
            "c_avx512_branchless_i32_8",
            "c_avx512_branchless_i32_16",
            "c_avx512_branchless_unroll2_i32_16",
        ):
            disasm[fn] = analyze_disasm(disassemble_symbol(so_avx, f"<{fn}>"))
        for fn in ("c_scalar_branchless_i64", "c_scalar_branchless_i32"):
            disasm[fn] = analyze_disasm(disassemble_symbol(so_sca, f"<{fn}>"))

        max_bytes = args.n * 16 + 4096
        worker = MemfdPerfWorker(worker_bin, max_bytes)
        try:
            results = {
                "meta": {
                    "n": args.n,
                    "warmup": args.warmup,
                    "iters": args.iters,
                    "selectivities": [0.01, 0.10, 0.50, 0.90],
                    "cpu": platform.processor() or "x86_64",
                    "scalar_only_verified": built["scalar_only"],
                    "sha256": built["sha256"],
                    "verification_timings_s": built["timings"],
                },
                "disassembly": disasm,
                "benchmarks": {"i64": {}, "i32": {}},
            }

            i64_engines = [
                ("rattle_l0", "rattle", 100),
                ("rattle_l1_b8", "rattle", 101),
                ("rattle_l2_nobcast", "rattle", 102),
                ("rattle_l3_loop", "rattle", 103),
                ("rattle_l4_u2", "rattle", 104),
                ("rattle_l4_u4", "rattle", 105),
                ("rattle_b16", "rattle", 116),
                ("rattle_b64", "rattle", 164),
                ("rattle_b256", "rattle", 125),
                ("rattle_b1024", "rattle", 199),
                ("c_avx512_8", "c_avx", "c_avx512_branchless_i64"),
                ("c_avx512_u2", "c_avx", "c_avx512_branchless_unroll2_i64"),
                ("c_avx512_u4", "c_avx", "c_avx512_branchless_unroll4_i64"),
                ("c_scalar_branchless", "c_sca", "c_scalar_branchless_i64"),
            ]
            i32_engines = [
                ("rattle_l0", "rattle", 200),
                ("rattle_l1_b8", "rattle", 201),
                ("rattle_l2_nobcast_8", "rattle", 202),
                ("rattle_l3_loop_8", "rattle", 203),
                ("rattle_l4_16", "rattle", 204),
                ("rattle_l4_u2_16", "rattle", 205),
                ("rattle_b16", "rattle", 216),
                ("rattle_b64", "rattle", 264),
                ("rattle_b256", "rattle", 225),
                ("rattle_b1024", "rattle", 299),
                ("c_avx512_8", "c_avx", "c_avx512_branchless_i32_8"),
                ("c_avx512_16", "c_avx", "c_avx512_branchless_i32_16"),
                ("c_avx512_u2_16", "c_avx", "c_avx512_branchless_unroll2_i32_16"),
                ("c_scalar_branchless", "c_sca", "c_scalar_branchless_i32"),
            ]

            for dtype, engines in (("i64", i64_engines), ("i32", i32_engines)):
                np_dt = np.int64 if dtype == "i64" else np.int32
                c_ptr = i64_p if dtype == "i64" else i32_p
                out_buf = np.empty(args.n + 32, dtype=np_dt)
                out_c = out_buf.ctypes.data_as(c_ptr)

                for sel in (0.01, 0.10, 0.50, 0.90):
                    sel_key = f"{int(sel * 100)}%"
                    arr, thresh, expected = make_data(dtype, args.n, sel)
                    exp_sha = sha256_bytes(expected.tobytes())
                    exp_len = len(expected)
                    arr_c = arr.ctypes.data_as(c_ptr)

                    worker.load(dtype, arr, thresh)

                    sha_ok = {}
                    for name, kind, spec in engines:
                        if kind == "rattle":
                            w = worker.run_op(spec, args.n)
                            out_bytes = worker.dump_output(dtype, args.n)
                        elif kind == "c_avx":
                            w = getattr(lib_avx, spec)(arr_c, thresh, out_c, args.n)
                            out_bytes = out_buf[:w].tobytes()
                        else:
                            w = getattr(lib_sca, spec)(arr_c, thresh, out_c, args.n)
                            out_bytes = out_buf[:w].tobytes()
                        got_sha = sha256_bytes(out_bytes)
                        if w != exp_len or got_sha != exp_sha:
                            raise RuntimeError(f"MISMATCH on {dtype} {sel_key} {name}: len {w} vs {exp_len}")
                        sha_ok[name] = got_sha

                    for _ in range(args.warmup):
                        for name, kind, spec in engines:
                            if kind == "rattle":
                                worker.run_op(spec, args.n)
                            elif kind == "c_avx":
                                getattr(lib_avx, spec)(arr_c, thresh, out_c, args.n)
                            else:
                                getattr(lib_sca, spec)(arr_c, thresh, out_c, args.n)

                    samples = {name: [] for name, _, _ in engines}
                    m = len(engines)
                    for it in range(args.iters):
                        rot = engines[it % m :] + engines[: it % m]
                        for name, kind, spec in rot:
                            t0 = time.perf_counter()
                            if kind == "rattle":
                                worker.run_op(spec, args.n)
                            elif kind == "c_avx":
                                getattr(lib_avx, spec)(arr_c, thresh, out_c, args.n)
                            else:
                                getattr(lib_sca, spec)(arr_c, thresh, out_c, args.n)
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            samples[name].append(dt_ms)

                    cell = {
                        "expected_count": exp_len,
                        "expected_sha256": exp_sha,
                        "all_sha256_matched": True,
                        "engines": {},
                    }
                    for name, _, _ in engines:
                        xs = samples[name]
                        med = statistics.median(xs)
                        cell["engines"][name] = {
                            "median_ms": round(med, 5),
                            "min_ms": round(min(xs), 5),
                            "max_ms": round(max(xs), 5),
                            "stdev_ms": round(statistics.stdev(xs), 5) if len(xs) > 1 else 0.0,
                            "ns_per_row": round(med * 1e6 / args.n, 4),
                            "mrows_per_s": round(args.n / (med * 1e3), 2),
                            "samples_ms": [round(x, 5) for x in xs],
                            "sha256": sha_ok[name],
                        }
                    results["benchmarks"][dtype][sel_key] = cell
                    c_fast_key = min(
                        [k for k in cell["engines"] if k.startswith("c_avx512")],
                        key=lambda k: cell["engines"][k]["median_ms"],
                    )
                    r_fast_key = min(
                        [k for k in cell["engines"] if k.startswith("rattle_l")],
                        key=lambda k: cell["engines"][k]["median_ms"],
                    )
                    cf = cell["engines"][c_fast_key]["median_ms"]
                    rf = cell["engines"][r_fast_key]["median_ms"]
                    l0 = cell["engines"]["rattle_l0"]["median_ms"]
                    print(
                        f"[{dtype} {sel_key:>3}] L0={l0:.3f}ms  best_Rattle({r_fast_key})={rf:.3f}ms  "
                        f"fastest_C({c_fast_key})={cf:.3f}ms  ratio={rf/cf:.3f}x  L0->best={l0/rf:.2f}x  SHA=OK"
                    )
        finally:
            worker.close()

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Wrote results to {out_path}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument(
        "--out",
        type=str,
        default=str(REPO / "rattle_simd_perf/bench/results/perf_gap_results.json"),
    )
    args = ap.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
