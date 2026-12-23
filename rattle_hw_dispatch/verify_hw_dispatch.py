#!/usr/bin/env python3
"""Track 3 verification: CPUID, C compile, parity, benches, optional rattle.

Usage:
    python3 rattle_hw_dispatch/verify_hw_dispatch.py
    python3 rattle_hw_dispatch/verify_hw_dispatch.py --quick
    python3 rattle_hw_dispatch/verify_hw_dispatch.py --rattle-only

Never fabricates rattle theorem/verdict output. If `rattle` is not on PATH
and RATTLE_BIN / RATTLE_ROOT are unset, Rattle status is recorded as
pending_host_rattle with the exact command to run on a host with the toolchain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from rattle_hw_dispatch.c_kernels import compile_bench, compile_kernels, load_kernels, run_c_kernel
from rattle_hw_dispatch.cpuid import CpuProfile, probe_host
from rattle_hw_dispatch.dispatcher import Dispatcher
from rattle_hw_dispatch.isa_audit import (
    audit_rattle_avx2_sources,
    audit_rattle_avx512f_sources,
    audit_shared_object,
)
from rattle_hw_dispatch.metadata import (
    CANDIDATES_DIR,
    MANIFEST_PATH,
    TRUSTED_COMPUTING_BASE,
    VerificationStatus,
    artifact_sha256_map,
    default_candidates,
    dump_manifest,
    load_manifest,
    spec_sha256_of_file,
)
from rattle_hw_dispatch.reference import filter_project_reduce

FORBIDDEN = ("axiom", "admit", "sorry", "postulate", "unsafe", "trusted")
C_SYMBOLS = (
    "scalar_ref",
    "scalar_bounds_checked",
    "scalar_bounds_elim",
    "branchless",
    "fused_unroll2",
    "fused_unroll4",
    "aligned_tiled",
    "unaligned_untiled",
    "avx2",
    "avx512f",
    "avx512vl_bw_dq",
    "avx512_vbmi2",
)


def find_rattle() -> Path | None:
    env = os.environ.get("RATTLE_BIN")
    if env and Path(env).exists():
        return Path(env)
    which = shutil.which("rattle")
    if which:
        return Path(which)
    rr = os.environ.get("RATTLE_ROOT")
    if rr:
        cand = Path(rr) / "build" / "rattle"
        if cand.exists():
            return cand
    home = Path.home() / "rattle" / "build" / "rattle"
    if home.exists():
        return home
    return None


def audit_forbidden_tokens() -> dict:
    files = sorted(list(HERE.rglob("*.rt")) + list(HERE.rglob("*.antt")))
    hits = []
    import re

    word_re = re.compile(r"\b(" + "|".join(FORBIDDEN) + r")\b")
    for p in files:
        for lineno, line in enumerate(p.read_text().splitlines(), 1):
            stripped = line.split("--", 1)[0].split("//", 1)[0]
            m = word_re.search(stripped)
            if m:
                hits.append(f"{p}:{lineno}:{m.group(1)}")
    if hits:
        raise AssertionError("forbidden tokens: " + "; ".join(hits))
    return {"files": len(files), "hits": 0}


def make_payload(n: int, seed: int = 1, sel: float = 0.25, null_rate: float = 0.1):
    rng = seed * 0x9E3779B97F4A7C15
    def nxt() -> int:
        nonlocal rng
        rng = (rng * 6364136223846793005 + 1) & ((1 << 64) - 1)
        return rng

    a, b, c = [], [], []
    bv = bytearray((n + 7) // 8)
    p = 0.0 if null_rate >= 0.999 else min(1.0, sel / (1.0 - null_rate))
    for i in range(n):
        b.append(int(nxt() % 1000))
        is_null = (nxt() % 1000000) / 1000000.0 < null_rate
        if not is_null:
            bv[i >> 3] |= 1 << (i & 7)
        if (nxt() % 1000000) / 1000000.0 < p:
            a.append(101 + int(nxt() % 1000))
            c.append(int(nxt() % 500))
        else:
            a.append(int(nxt() % 101))
            c.append(int(nxt() % 1000))
    return a, b, c, bytes(bv)


def kernel_runtime_ok(cpu: CpuProfile, sym: str) -> bool:
    """Exact per-variant CPUID flags AND XCR0 OS-enabled state. Not /proc/cpuinfo."""
    if sym == "avx2":
        return cpu.has("avx2") and cpu.os_avx
    if sym == "avx512f":
        return cpu.has("avx512f") and cpu.os_avx512
    if sym == "avx512vl_bw_dq":
        return (
            cpu.has_all(("avx512f", "avx512vl", "avx512bw", "avx512dq"))
            and cpu.os_avx512
        )
    if sym == "avx512_vbmi2":
        return (
            cpu.has_all(("avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2"))
            and cpu.os_avx512
        )
    return True


def run_c_parity(lib, cpu, sizes) -> list[dict]:
    rows = []
    for n in sizes:
        a, b, c, bv = make_payload(n, seed=n, sel=0.25)
        ref = filter_project_reduce(a, b, c, bv)
        for sym in C_SYMBOLS:
            if not kernel_runtime_ok(cpu, sym):
                rows.append({"n": n, "symbol": sym, "status": "skipped_cpuid"})
                continue
            if hasattr(lib, "hw_kernel_supported") and not lib.hw_kernel_supported(sym.encode("ascii")):
                rows.append({"n": n, "symbol": sym, "status": "skipped_hw_kernel_supported"})
                continue
            got = run_c_kernel(lib, sym, a, b, c, bv, unaligned=(sym == "unaligned_untiled"))
            ok = (
                got.written == ref.written
                and got.reduce_sum == ref.reduce_sum
                and got.values == ref.values
            )
            rows.append(
                {
                    "n": n,
                    "symbol": sym,
                    "status": "ok" if ok else "mismatch",
                    "written": got.written,
                    "ref_written": ref.written,
                }
            )
            if not ok:
                raise AssertionError(f"C parity mismatch {sym} n={n} got={got} ref={ref}")
    return rows


def run_rattle(work: Path) -> dict:
    rattle = find_rattle()
    if rattle is None:
        return {
            "status": "pending_host_rattle",
            "reason": "rattle binary not found (PATH, RATTLE_BIN, or RATTLE_ROOT)",
            "host_box_commands": [
                "python3 rattle_hw_dispatch/verify_hw_dispatch.py --rattle-only",
                "rattle theorem  # invoked via phase2/rattle_driver.py verify_library",
                "rattle verdict -O3 --processor x86-64-v4+vbmi2+vnni+vpopcntdq",
            ],
        }
    sys.path.insert(0, str(REPO / "phase2"))
    import rattle_driver as d  # noqa: E402

    crate = HERE / "candidates"
    t0 = time.time()
    lib_info = d.verify_library(
        crate_name="hw_dispatch",
        root_rt=str(crate / "src/lib.rt"),
        out_dir=str(work / "hw_dispatch"),
        specs=[("Lib.antt", str(crate / "specs/Lib.antt"))],
        proofs=[
            ("Invariants.antt", str(crate / "proofs/Invariants.antt")),
            ("PredTileAvx512.antt", str(crate / "proofs/PredTileAvx512.antt")),
            ("PredTileAvx2.antt", str(crate / "proofs/PredTileAvx2.antt")),
            ("Lib.antt", str(crate / "proofs/Lib.antt")),
        ],
        processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        threads=8,
    )
    theorem_s = time.time() - t0
    t1 = time.time()
    har = crate / "harness"
    bin_info = d.verify_and_build_binary(
        crate_name="harness",
        root_rt=str(har / "src/main.rt"),
        out_dir=str(work / "harness"),
        deps=[lib_info],
        proofs=[("Invariants.antt", str(har / "proofs/Invariants.antt")), ("Lib.antt", str(har / "proofs/Lib.antt"))],
        processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        o3=True,
        threads=8,
    )
    verdict_s = time.time() - t1
    rc = subprocess.run([bin_info["binary"]], check=False).returncode
    artifacts = artifact_sha256_map(
        [
            crate / "specs" / "Lib.antt",
            crate / "proofs" / "Lib.antt",
            crate / "proofs" / "Invariants.antt",
            crate / "proofs" / "PredTileAvx2.antt",
            crate / "proofs" / "PredTileAvx512.antt",
            crate / "src" / "lib.rt",
            Path(bin_info["binary"]) if bin_info.get("binary") else crate,
        ]
    )
    status = "verified" if rc == 0 else "failed"
    if rc != 0:
        status = "failed"
    return {
        "status": status,
        "rattle_bin": str(rattle),
        "theorem_seconds": theorem_s,
        "verdict_seconds": verdict_s,
        "library_timings": lib_info.get("timings"),
        "harness_timings": bin_info.get("timings"),
        "harness_exit": rc,
        "binary": bin_info.get("binary"),
        "artifact_sha256": artifacts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--rattle-only", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()

    audit = audit_forbidden_tokens()
    print(f"Trust audit PASSED: 0 forbidden tokens across {audit['files']} .rt/.antt files")
    rattle_avx2 = audit_rattle_avx2_sources()
    rattle_avx512 = audit_rattle_avx512f_sources()
    if not rattle_avx2["ok"] or not rattle_avx512["ok"]:
        raise AssertionError(f"Rattle ISA source audit failed: avx2={rattle_avx2} avx512={rattle_avx512}")
    print("Rattle AVX2 VEX / AVX-512 kandq+kmovq (BW) source audit PASSED")

    spec_hash = spec_sha256_of_file()
    print(f"spec_sha256={spec_hash}")

    cpu = probe_host()
    print("CPU:", json.dumps(cpu.to_json()))

    rattle_info = {"status": "skipped"}
    if args.rattle_only or find_rattle() is not None:
        work = Path(tempfile.mkdtemp(prefix="hw_dispatch_rattle_"))
        rattle_info = run_rattle(work)
        print("Rattle:", json.dumps({k: v for k, v in rattle_info.items() if k != "library_timings"}))
    else:
        rattle_info = run_rattle(Path("/tmp/unused"))
        print("Rattle: pending_host_rattle (binary not installed on this VM)")

    harness_ok = rattle_info.get("status") == "verified" and rattle_info.get("harness_exit") == 0
    if rattle_info.get("status") == "pending_host_rattle":
        status = VerificationStatus.PENDING_HOST_RATTLE.value
    elif harness_ok:
        status = VerificationStatus.VERIFIED.value
    else:
        status = VerificationStatus.FAILED.value
    records = default_candidates(spec_hash, status)
    proof_paths = [
        CANDIDATES_DIR / "specs" / "Lib.antt",
        CANDIDATES_DIR / "proofs" / "Lib.antt",
        CANDIDATES_DIR / "proofs" / "Invariants.antt",
        CANDIDATES_DIR / "proofs" / "PredTileAvx2.antt",
        CANDIDATES_DIR / "proofs" / "PredTileAvx512.antt",
        CANDIDATES_DIR / "src" / "lib.rt",
        CANDIDATES_DIR / "harness" / "src" / "main.rt",
    ]
    artifacts = artifact_sha256_map(proof_paths)
    source_artifacts = dict(artifacts)
    artifacts.update(rattle_info.get("artifact_sha256") or {})
    dump_manifest(records, artifact_sha256=source_artifacts)
    print(f"Wrote {MANIFEST_PATH} ({len(records)} candidates, rattle_status={status})")
    print("TCB:", "; ".join(TRUSTED_COMPUTING_BASE))

    if args.rattle_only:
        return

    parity = []
    benches = {}
    isa_reports = {}
    for cc in ("gcc", "clang"):
        print(f"Compiling C kernels with {cc} -O3 ...")
        so = compile_kernels(cc)
        lib = load_kernels(so)
        isa = audit_shared_object(so)
        isa_reports[cc] = isa
        print(f"ISA objdump audit ({cc}): ok={isa['ok']} checked={isa['checked']}")
        if not isa["ok"]:
            raise AssertionError(f"ISA objdump audit failed ({cc}): {isa}")
        artifacts[str(so)] = hashlib.sha256(so.read_bytes()).hexdigest()
        sizes = (8, 64, 4096, 65536) if not args.quick else (8, 64, 4096)
        parity.extend({"compiler": cc, **row} for row in run_c_parity(lib, cpu, sizes))
        print(f"C parity OK ({cc}): {sum(1 for r in parity if r.get('compiler')==cc and r['status']=='ok')} cases")

        if args.skip_bench:
            continue
        bench_bin = HERE / "candidates" / f"bench_kernels_{cc}"
        compile_bench(cc, bench_bin)
        artifacts[str(bench_bin)] = hashlib.sha256(bench_bin.read_bytes()).hexdigest()
        cmd = [str(bench_bin), "--compiler", cc]
        if args.quick:
            cmd.append("--quick")
        print(f"Running {cc} microbenchmarks ...")
        out = subprocess.check_output(cmd, text=True)
        benches[cc] = json.loads(out)

    # Dispatcher smoke on this VM: require_verified=False so pending Rattle
    # candidates can still be filtered by CPUID. Empirical pick uses C runners.
    so = compile_kernels("gcc")
    lib = load_kernels(so)

    def make_runner(sym: str):
        def _run(a, b, c, bv, _unroll=1):
            return run_c_kernel(lib, sym, list(a), list(b), list(c), bytes(bv),
                                unaligned=(sym == "unaligned_untiled"))
        return _run

    manifest = load_manifest()
    runners = {r.candidate_id: make_runner(r.c_symbol) for r in manifest if r.c_symbol}
    disp = Dispatcher(
        manifest,
        cpu,
        spec_hash,
        runners=runners,
        require_verified=False,
        cache_path=HERE / "results" / "dispatch_cache.json",
    )
    a, b, c, bv = make_payload(4096, seed=7, sel=0.125)
    decision = disp.select(a, b, c, bv, empirical=True, repeats=3)
    print("Dispatcher decision:", decision)
    dump_manifest(records, artifact_sha256=source_artifacts)

    result = {
        "vm": {
            "platform": platform.platform(),
            "python": sys.version,
            "cpu": cpu.to_json(),
        },
        "spec_sha256": spec_hash,
        "trust_audit": audit,
        "tcb": list(TRUSTED_COMPUTING_BASE),
        "rattle_isa_source_audit": {"avx2": rattle_avx2, "avx512f": rattle_avx512},
        "objdump_isa_audit": isa_reports,
        "rattle": rattle_info,
        "c_parity": parity,
        "benches": {k: {"compiler": v.get("compiler"), "host_avx2": v.get("host_avx2"),
                         "host_avx512f": v.get("host_avx512f"),
                         "host_os_avx512": v.get("host_os_avx512"),
                         "n_measurements": len(v.get("measurements", []))}
                    for k, v in benches.items()},
        "dispatch": {
            "candidate_id": decision.candidate_id,
            "reason": decision.reason,
            "eligible_ids": list(decision.eligible_ids),
            "parity_digest": decision.parity_digest,
            "median_ns": decision.median_ns,
        },
    }
    out_path = HERE / "results" / "verify_hw_dispatch.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    if benches:
        (HERE / "results" / "bench_gcc.json").write_text(json.dumps(benches.get("gcc"), indent=2) + "\n")
        if "clang" in benches:
            (HERE / "results" / "bench_clang.json").write_text(json.dumps(benches.get("clang"), indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
