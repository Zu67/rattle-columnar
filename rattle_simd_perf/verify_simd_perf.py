#!/usr/bin/env python3
"""
Verification, Forbidden-Token Audit, Runtime Property Tests, and Adversarial Mutation Suite
for rattle_simd_perf (AVX-512 Performance Gap Study).

Usage:
  python3 rattle_simd_perf/verify_simd_perf.py
  python3 rattle_simd_perf/verify_simd_perf.py --mutations
"""
import argparse
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PERF_DIR = REPO / "rattle_simd_perf"
sys.path.insert(0, str(REPO / "phase2"))
import rattle_driver as d


FORBIDDEN_RT = [
    r"\bunsafe\b",
    r"\bstd::arch\b",
    r"\bcore::arch\b",
    r"\basm!\b",
    r"\bglobal_asm!\b",
    r'extern\s+"C"',
]
FORBIDDEN_ANTT = [
    r"\baxiom\b",
    r"\badmit\b",
    r"\bsorry\b",
    r"\bpostulate\b",
    r"\btrusted\b",
]


def strip_comments_rt(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text


def strip_comments_antt(text: str) -> str:
    return re.sub(r"--.*", "", text)


def audit_forbidden_tokens():
    violations = []
    for p in sorted(PERF_DIR.rglob("*.rt")):
        body = strip_comments_rt(p.read_text())
        for pat in FORBIDDEN_RT:
            if re.search(pat, body):
                violations.append(f"{p.relative_to(REPO)} matches {pat}")
    for p in sorted(PERF_DIR.rglob("*.antt")):
        body = strip_comments_antt(p.read_text())
        for pat in FORBIDDEN_ANTT:
            if re.search(pat, body):
                violations.append(f"{p.relative_to(REPO)} matches {pat}")
    # Pure-Rattle consumer check: zero RattleAssembly imports in bench/worker/
    for p in sorted((PERF_DIR / "bench/worker").rglob("*.antt")):
        body = strip_comments_antt(p.read_text())
        if "RattleAssembly" in body:
            violations.append(f"{p.relative_to(REPO)} imports RattleAssembly")
    for p in sorted((PERF_DIR / "bench/worker").rglob("*.rt")):
        body = strip_comments_rt(p.read_text())
        if "asm fn" in body or "RattleAssembly" in body:
            violations.append(f"{p.relative_to(REPO)} contains asm fn / RattleAssembly")
    if violations:
        raise RuntimeError("Forbidden token violations:\n  " + "\n  ".join(violations))
    print("[PASS] Static audit: 0 forbidden tokens; 0 RattleAssembly imports in bench/worker/")


def run_worker_tests(worker_bin: Path):
    max_bytes = 16384 * 16 + 4096
    fd = os.memfd_create("rattle_perf_verify", 0)
    os.ftruncate(fd, max_bytes)
    os.set_inheritable(fd, True)
    proc = subprocess.Popen(
        [str(worker_bin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        pass_fds=(fd,),
        bufsize=0,
    )

    def rpc(op: int, n: int, aux: int = 0) -> int:
        op_fd = ((fd & 0xFFFFFFFF) << 32) | (op & 0xFFFFFFFF)
        proc.stdin.write(struct.pack("<QQQ", op_fd, n, aux & 0xFFFFFFFFFFFFFFFF))
        proc.stdin.flush()
        val = struct.unpack("<Q", proc.stdout.read(8))[0]
        if val == 0xFFFFFFFFFFFFFFFF:
            raise RuntimeError(f"Worker error sentinel on op={op}, n={n}")
        return val

    try:
        rng = np.random.default_rng(42)
        i64_ops = [100, 101, 102, 103, 104, 105, 116, 164, 125, 199]
        i32_ops = [200, 201, 202, 203, 204, 205, 216, 264, 225, 299]

        # Edge cases + random sizes for i64
        i64_cases = [
            ("empty", np.array([], dtype=np.int64), 0),
            ("n=1_gt", np.array([5], dtype=np.int64), 4),
            ("n=7_mixed", np.array([-10, 0, 1, 2, -5, 99, 3], dtype=np.int64), 0),
            ("extremes_i64", np.array([-(1 << 63), -(1 << 63) + 1, -1, 0, 1, (1 << 63) - 2, (1 << 63) - 1, 0] * 5, dtype=np.int64), -1),
            ("all_pass_64", np.arange(1, 65, dtype=np.int64), 0),
            ("none_pass_64", np.arange(-64, 0, dtype=np.int64), 0),
            ("non_mult_1031", rng.integers(-5000, 5000, size=1031, dtype=np.int64), 1234),
            ("chunk_2100", rng.integers(-100000, 100000, size=2100, dtype=np.int64), -25000),
        ]
        total_checks = 0
        for label, arr, thresh in i64_cases:
            exp = arr[arr > thresh]
            exp_sha = hashlib.sha256(exp.tobytes()).hexdigest()
            os.pwrite(fd, arr.tobytes(), 0)
            rpc(1, len(arr), thresh & 0xFFFFFFFFFFFFFFFF)
            for op in i64_ops:
                w = rpc(op, len(arr))
                w2 = rpc(21, len(arr))
                got_bytes = os.pread(fd, w2 * 8, len(arr) * 8) if w2 > 0 else b""
                got_sha = hashlib.sha256(got_bytes).hexdigest()
                if w != len(exp) or w2 != len(exp) or got_sha != exp_sha:
                    raise RuntimeError(f"i64 test {label} op={op} FAILED: len {w} vs {len(exp)}")
                total_checks += 1

        i32_cases = [
            ("empty", np.array([], dtype=np.int32), 0),
            ("n=1_gt", np.array([5], dtype=np.int32), 4),
            ("n=15_mixed", np.array([-10, 0, 1, 2, -5, 99, 3, -1, 7, 8, 9, -9, 4, 5, 6], dtype=np.int32), 0),
            ("extremes_i32", np.array([-(1 << 31), -(1 << 31) + 1, -1, 0, 1, (1 << 31) - 2, (1 << 31) - 1, 0] * 5, dtype=np.int32), -1),
            ("all_pass_64", np.arange(1, 65, dtype=np.int32), 0),
            ("none_pass_64", np.arange(-64, 0, dtype=np.int32), 0),
            ("non_mult_1039", rng.integers(-5000, 5000, size=1039, dtype=np.int32), 1234),
            ("chunk_2100", rng.integers(-100000, 100000, size=2100, dtype=np.int32), -25000),
        ]
        for label, arr, thresh in i32_cases:
            exp = arr[arr > thresh]
            exp_sha = hashlib.sha256(exp.tobytes()).hexdigest()
            os.pwrite(fd, arr.tobytes(), 0)
            rpc(2, len(arr), thresh & 0xFFFFFFFF)
            for op in i32_ops:
                w = rpc(op, len(arr))
                w2 = rpc(22, len(arr))
                got_bytes = os.pread(fd, w2 * 4, len(arr) * 4) if w2 > 0 else b""
                got_sha = hashlib.sha256(got_bytes).hexdigest()
                if w != len(exp) or w2 != len(exp) or got_sha != exp_sha:
                    raise RuntimeError(f"i32 test {label} op={op} FAILED: len {w} vs {len(exp)}")
                total_checks += 1

        print(f"[PASS] Runtime property & boundary tests: {total_checks}/{total_checks} exact SHA-256 matches")
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=5)
        os.close(fd)


def run_mutations(work: Path, lib_simd: dict, lib_cmp: dict, lib_perf: dict):
    lib_rt_orig = (PERF_DIR / "src/lib.rt").read_text()
    worker_rt_orig = (PERF_DIR / "bench/worker/src/main.rt").read_text()

    lib_mutations = [
        (
            "M1_wrong_predicate_vpcmpeqq",
            lambda s: s.replace("vpcmpltq k1 zmm1 zmm0", "vpcmpeqq k1 zmm1 zmm0", 1),
        ),
        (
            "M2_wrong_write_advance",
            lambda s: s.replace("add rax r11", "add rax (imm 8)", 1),
        ),
        (
            "M3_wrong_tile_stride_i32_16",
            lambda s: s.replace("add r10 (imm 16)", "add r10 (imm 15)", 1),
        ),
        (
            "M4_drop_hoisted_broadcast",
            lambda s: s.replace("vpbroadcastq zmm1 r8", "vpxorq zmm1 zmm1 zmm1", 1),
        ),
    ]

    rejected = 0
    for name, fn in lib_mutations:
        mut_src = fn(lib_rt_orig)
        if mut_src == lib_rt_orig:
            raise RuntimeError(f"Mutation {name} did not change source!")
        mdir = work / f"mut_{name}"
        mdir.mkdir(parents=True, exist_ok=True)
        mut_rt = mdir / "lib.rt"
        mut_rt.write_text(mut_src)
        try:
            d.verify_library(
                crate_name="rattle_simd_perf",
                root_rt=str(mut_rt),
                out_dir=str(mdir / "out"),
                specs=[("Lib.antt", str(PERF_DIR / "specs/Lib.antt"))],
                proofs=[
                    ("Invariants.antt", str(PERF_DIR / "proofs/Invariants.antt")),
                    ("Lib.antt", str(PERF_DIR / "proofs/Lib.antt")),
                ],
                processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
                threads=8,
            )
            raise RuntimeError(f"MUTATION {name} WAS ACCEPTED! Soundness bug!")
        except RuntimeError as e:
            if "WAS ACCEPTED" in str(e):
                raise
            rejected += 1
            print(f"[PASS] Mutation {name}: REJECTED by rattle theorem")

    # M5: Worker consumer mutation (off-by-one scalar tail)
    mut_w = worker_rt_orig.replace("while i < n {\n        let ai = a[i];", "while i + 1 < n {\n        let ai = a[i];", 1)
    if mut_w == worker_rt_orig:
        raise RuntimeError("Mutation M5 did not change worker source!")
    mdir = work / "mut_M5_worker_tail"
    mdir.mkdir(parents=True, exist_ok=True)
    mut_wrt = mdir / "main.rt"
    mut_wrt.write_text(mut_w)
    try:
        d.verify_and_build_binary(
            crate_name="perf_worker",
            root_rt=str(mut_wrt),
            out_dir=str(mdir / "out"),
            specs=[("Lib.antt", str(PERF_DIR / "bench/worker/specs/Lib.antt"))],
            proofs=[
                ("Invariants.antt", str(PERF_DIR / "bench/worker/proofs/Invariants.antt")),
                ("Lib.antt", str(PERF_DIR / "bench/worker/proofs/Lib.antt")),
            ],
            deps=[lib_simd, lib_cmp, lib_perf],
            processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
            threads=8,
        )
        raise RuntimeError("MUTATION M5_worker_tail WAS ACCEPTED! Soundness bug!")
    except RuntimeError as e:
        if "WAS ACCEPTED" in str(e):
            raise
        rejected += 1
        print("[PASS] Mutation M5_worker_tail: REJECTED by rattle theorem")

    print(f"[PASS] Mutation suite: {rejected}/5 adversarial mutations rejected")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", action="store_true", help="Run adversarial mutation rejection suite")
    args = ap.parse_args()

    audit_forbidden_tokens()

    work = Path(tempfile.mkdtemp(prefix="rattle-perf-verify-"))
    try:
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
            root_rt=str(PERF_DIR / "src/lib.rt"),
            out_dir=str(work / "simd_perf"),
            specs=[("Lib.antt", str(PERF_DIR / "specs/Lib.antt"))],
            proofs=[
                ("Invariants.antt", str(PERF_DIR / "proofs/Invariants.antt")),
                ("Lib.antt", str(PERF_DIR / "proofs/Lib.antt")),
            ],
            processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
            threads=8,
        )
        print(f"[PASS] rattle_simd_perf library verified (theorem={lib_perf['timings']['theorem_s']:.2f}s, total={lib_perf['timings']['total_s']:.2f}s)")

        worker_res = d.verify_and_build_binary(
            crate_name="perf_worker",
            root_rt=str(PERF_DIR / "bench/worker/src/main.rt"),
            out_dir=str(work / "worker"),
            specs=[("Lib.antt", str(PERF_DIR / "bench/worker/specs/Lib.antt"))],
            proofs=[
                ("Invariants.antt", str(PERF_DIR / "bench/worker/proofs/Invariants.antt")),
                ("Lib.antt", str(PERF_DIR / "bench/worker/proofs/Lib.antt")),
            ],
            deps=[lib_simd, lib_cmp, lib_perf],
            processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
            threads=8,
        )
        print(
            f"[PASS] perf_worker verified & compiled -O3 "
            f"(theorem={worker_res['timings']['theorem_s']:.2f}s, verdict={worker_res['timings']['verdict_s']:.2f}s)"
        )

        run_worker_tests(Path(worker_res["binary"]))

        if args.mutations:
            run_mutations(work, lib_simd, lib_cmp, lib_perf)

        print("ALL VERIFICATION CHECKS PASSED.")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
