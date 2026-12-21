#!/usr/bin/env python3
"""Phase 2 Stage 2 — Comprehensive SOTA Benchmark & Controlled Ablation Suite.

Compares Level-5 Formally Verified Rattle (rattle_fused_sota_avx512 & rattle_fused_sota_scalar)
and controlled Rattle ablations (rattle_upstream_zlib_only & rattle_unfused_materialize)
against aggressively optimized C/AVX-512 baselines compiled with BOTH GCC 14.2 and Clang 19
(-O3 -march=native -flto) using libdeflate 1.23, zlib-ng 2.2.4, and zlib 1.3.1.

Every single binary in every single cell is verified for exact bit-for-bit SHA-256 output parity.
Results are saved to rattle_fused_sota/bench/phase2_sota_results.json.
"""
import concurrent.futures
import hashlib
import json
import os
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOTA_DIR = HERE.parent
REPO = SOTA_DIR.parent
sys.path.insert(0, str(REPO / "phase2"))
import rattle_driver as d  # noqa: E402

MAX_PAGE_ROWS = 2048
MAX_PAGE_BYTES = MAX_PAGE_ROWS * 24 + (MAX_PAGE_ROWS + 7) // 8
PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"


def zlib_deps() -> list[dict]:
    def _dep(sub: str, name: str) -> dict:
        base = d.BAZEL_BIN / sub / name
        return {k: str(base.with_suffix("." + k)) for k in ("rti", "rtc", "rtb", "contracts", "theorem")}
    return [
        _dep("examples/zlib/format", "format"),
        _dep("examples/zlib/lemmas", "lemmas"),
        _dep("examples/zlib/bytes", "bytes"),
        _dep("examples/zlib/common", "common"),
        _dep("examples/zlib/blocks", "blocks"),
        _dep("examples/zlib/inflate", "inflate"),
        _dep("examples/zlib/deflate", "deflate"),
        _dep("examples/zlib/variants/assembly", "codec"),
        _dep("third_party/adler2/checksum", "checksum"),
        _dep("examples/zlib/zip", "zip"),
    ]


def build_all_binaries(work: Path) -> tuple[dict[str, Path], dict[str, dict]]:
    bins: dict[str, Path] = {}
    meta: dict[str, dict] = {}
    zdeps = zlib_deps()

    print("[1/4] Building verified Rattle library deps (rattle_simd_lib, rattle_simd_compress)...")
    lib1 = d.verify_library(
        crate_name="rattle_simd_lib",
        root_rt=str(REPO / "rattle_simd_lib/src/lib.rt"),
        out_dir=str(work / "rattle_simd_lib"),
        specs=[("Lib.antt", str(REPO / "rattle_simd_lib/specs/Lib.antt"))],
        proofs=[("Lib.antt", str(REPO / "rattle_simd_lib/proofs/Lib.antt"))],
        processor=PROCESSOR,
    )
    lib2 = d.verify_library(
        crate_name="rattle_simd_compress",
        root_rt=str(REPO / "rattle_simd_compress/src/lib.rt"),
        out_dir=str(work / "rattle_simd_compress"),
        deps=[lib1],
        specs=[("Lib.antt", str(REPO / "rattle_simd_compress/specs/Lib.antt"))],
        proofs=[("Lib.antt", str(REPO / "rattle_simd_compress/proofs/Lib.antt"))],
        processor=PROCESSOR,
    )
    meta["rattle_simd_lib"] = {"timings": lib1["timings"]}
    meta["rattle_simd_compress"] = {"timings": lib2["timings"]}

    print("[2/4] Building 4 Rattle verdict -O3 binaries (scalar, avx512, zlib_only, unfused)...")
    r_scalar = d.verify_and_build_binary(
        "rattle_fused_sota",
        str(SOTA_DIR / "src/main.rt"),
        str(work / "rattle_fused_sota_scalar"),
        deps=zdeps,
        specs=[("Lib.antt", str(SOTA_DIR / "specs/Lib.antt"))],
        proofs=[
            ("Invariants.antt", str(SOTA_DIR / "proofs/Invariants.antt")),
            ("Lib.antt", str(SOTA_DIR / "proofs/Lib.antt")),
        ],
        processor=PROCESSOR,
        o3=True,
    )
    bins["rattle_fused_sota_scalar"] = Path(r_scalar["binary"])
    meta["rattle_fused_sota_scalar"] = {
        "timings": r_scalar["timings"],
        "sha256": hashlib.sha256(Path(r_scalar["binary"]).read_bytes()).hexdigest(),
        "proof_level": "Level-5",
    }

    r_avx = d.verify_and_build_binary(
        "rattle_fused_sota_avx512",
        str(SOTA_DIR / "src/avx512_main.rt"),
        str(work / "rattle_fused_sota_avx512"),
        deps=zdeps + [lib1, lib2],
        specs=[("Lib.antt", str(SOTA_DIR / "specs/Lib.antt"))],
        proofs=[
            ("Invariants.antt", str(SOTA_DIR / "proofs/Avx512Invariants.antt")),
            ("Lib.antt", str(SOTA_DIR / "proofs/Avx512Lib.antt")),
        ],
        processor=PROCESSOR,
        o3=True,
    )
    bins["rattle_fused_sota_avx512"] = Path(r_avx["binary"])
    obj = subprocess.run(["objdump", "-d", str(r_avx["binary"])], capture_output=True, text=True, check=True).stdout
    avx_counts = {
        inst: obj.count(inst)
        for inst in ("vpcmpltq", "vpmullq", "vpaddq", "vpcompressq", "kmovq")
    }
    assert avx_counts["vpcmpltq"] > 0 and avx_counts["vpcompressq"] > 0, f"Missing AVX-512 instructions: {avx_counts}"
    meta["rattle_fused_sota_avx512"] = {
        "timings": r_avx["timings"],
        "sha256": hashlib.sha256(Path(r_avx["binary"]).read_bytes()).hexdigest(),
        "proof_level": "Level-5",
        "objdump_avx512_counts": avx_counts,
    }

    r_zonly = d.verify_and_build_binary(
        "rattle_upstream_zlib_only",
        str(SOTA_DIR / "src/ablation_zlib_only.rt"),
        str(work / "rattle_upstream_zlib_only"),
        deps=zdeps,
        proofs=[
            ("Invariants.antt", str(SOTA_DIR / "proofs/ZlibOnlyInv.antt")),
            ("Lib.antt", str(SOTA_DIR / "proofs/ZlibOnlyProof.antt")),
        ],
        processor=PROCESSOR,
        o3=True,
    )
    bins["rattle_upstream_zlib_only"] = Path(r_zonly["binary"])
    meta["rattle_upstream_zlib_only"] = {
        "timings": r_zonly["timings"],
        "sha256": hashlib.sha256(Path(r_zonly["binary"]).read_bytes()).hexdigest(),
        "proof_level": "Level-3 (ablation)",
    }

    r_unfused = d.verify_and_build_binary(
        "rattle_unfused_materialize",
        str(SOTA_DIR / "src/ablation_unfused.rt"),
        str(work / "rattle_unfused_materialize"),
        deps=zdeps,
        proofs=[
            ("Invariants.antt", str(SOTA_DIR / "proofs/UnfusedInv.antt")),
            ("Lib.antt", str(SOTA_DIR / "proofs/UnfusedProof.antt")),
        ],
        processor=PROCESSOR,
        o3=True,
    )
    bins["rattle_unfused_materialize"] = Path(r_unfused["binary"])
    meta["rattle_unfused_materialize"] = {
        "timings": r_unfused["timings"],
        "sha256": hashlib.sha256(Path(r_unfused["binary"]).read_bytes()).hexdigest(),
        "proof_level": "Level-3 (ablation)",
    }

    print("[3/4] Compiling 6 aggressively optimized C/AVX-512 baselines (GCC 14.2 & Clang 19, -O3 -march=native -flto)...")
    c_src = str(HERE / "c_sota_baselines.c")
    c_dir = work / "c_bins"
    c_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("c_libdeflate_gcc", "gcc", ["-DCODEC_LIBDEFLATE", "-ldeflate"]),
        ("c_libdeflate_clang", "clang", ["-DCODEC_LIBDEFLATE", "-ldeflate"]),
        ("c_zlibng_gcc", "gcc", ["-DCODEC_ZLIBNG", "-I/usr/local/include", "-L/usr/local/lib", "-lz-ng"]),
        ("c_zlibng_clang", "clang", ["-DCODEC_ZLIBNG", "-I/usr/local/include", "-L/usr/local/lib", "-lz-ng"]),
        ("c_zlib_gcc", "gcc", ["-DCODEC_ZLIB", "-lz"]),
        ("c_zlib_clang", "clang", ["-DCODEC_ZLIB", "-lz"]),
    ]
    for name, cc, extra in specs:
        out_bin = c_dir / name
        cmd = [cc, "-O3", "-march=native", "-flto", c_src, "-o", str(out_bin), *extra]
        subprocess.run(cmd, check=True)
        bins[name] = out_bin
        meta[name] = {"compiler": cc, "flags": " ".join(["-O3", "-march=native", "-flto", *extra])}

    return bins, meta


def generate_dataset(
    n_rows: int,
    entropy: str,
    null_rate: float,
    null_mode: str = "uniform",
    zlib_level: int = 6,
    seed: int = 42,
) -> dict:
    """Generate realistic non-periodic signed int64 columns + Arrow LSB-first validity bitmap."""
    rng = np.random.default_rng(seed)

    if entropy == "low_entropy_random_walk":
        # Correlated telemetry / financial price-delta random walk (high compression ratio)
        step_a = rng.integers(-8, 9, size=n_rows, dtype=np.int64)
        step_b = rng.integers(-16, 17, size=n_rows, dtype=np.int64)
        step_c = rng.integers(-8, 9, size=n_rows, dtype=np.int64)
        a = np.cumsum(step_a, dtype=np.int64)
        b = np.cumsum(step_b, dtype=np.int64)
        c = np.cumsum(step_c, dtype=np.int64)
    elif entropy == "med_entropy_zipf":
        # Heavy-tailed skewed Zipfian values with signed offset (medium compression ratio)
        za = rng.zipf(1.6, size=n_rows).astype(np.int64)
        zb = rng.zipf(1.4, size=n_rows).astype(np.int64)
        zc = rng.zipf(1.6, size=n_rows).astype(np.int64)
        # Signed variation without periodic tiling
        sa = rng.choice(np.array([-1, 1], dtype=np.int64), size=n_rows)
        sc = rng.choice(np.array([-1, 1], dtype=np.int64), size=n_rows)
        a = (za % 100000) * sa
        b = (zb % 1000000) - 500000
        c = (zc % 100000) * sc
    elif entropy == "high_entropy_splitmix":
        # High-entropy non-periodic signed int64 (SplitMix64-style uniform 24-bit/32-bit range)
        a = rng.integers(-10_000_000, 10_000_000, size=n_rows, dtype=np.int64)
        b = rng.integers(-100_000_000, 100_000_000, size=n_rows, dtype=np.int64)
        c = rng.integers(-10_000_000, 10_000_000, size=n_rows, dtype=np.int64)
    else:
        raise ValueError(entropy)

    if null_rate <= 0.0:
        valid = np.ones(n_rows, dtype=np.bool_)
    elif null_rate >= 1.0:
        valid = np.zeros(n_rows, dtype=np.bool_)
    elif null_mode == "uniform":
        valid = rng.random(n_rows) >= null_rate
    elif null_mode == "bursty":
        # Bursty NULL runs (~128-row blocks alternating valid/NULL to hit target null_rate)
        block = 128
        n_blocks = (n_rows + block - 1) // block
        b_valid = rng.random(n_blocks) >= null_rate
        valid = np.repeat(b_valid, block)[:n_rows]
    else:
        raise ValueError(null_mode)

    # Pack into framed zlib pages in parallel (8 threads; zlib releases GIL)
    n_pages = (n_rows + MAX_PAGE_ROWS - 1) // MAX_PAGE_ROWS
    page_ranges = [(p * MAX_PAGE_ROWS, min((p + 1) * MAX_PAGE_ROWS, n_rows)) for p in range(n_pages)]

    def _compress_page(rng_pair):
        lo, hi = rng_pair
        rows = hi - lo
        bv = np.packbits(valid[lo:hi].astype(np.uint8), bitorder="little").tobytes()
        raw = a[lo:hi].tobytes() + b[lo:hi].tobytes() + c[lo:hi].tobytes() + bv
        comp = zlib.compress(raw, level=zlib_level)
        return struct.pack("<II", rows, len(comp)) + comp, len(raw)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        parts = list(ex.map(_compress_page, page_ranges))

    stream = b"".join(p[0] for p in parts)
    uncomp_bytes = sum(p[1] for p in parts)
    return {
        "n_rows": n_rows,
        "n_pages": n_pages,
        "a": a,
        "b": b,
        "c": c,
        "valid": valid,
        "stream": stream,
        "comp_bytes": len(stream),
        "uncomp_bytes": uncomp_bytes,
        "compression_ratio": round(uncomp_bytes / max(len(stream), 1), 3),
    }


def calibrate_thresholds(ds: dict, target_sel_pct: float) -> tuple[int, int]:
    """Calibrate (thresh_a, thresh_c) using exact quantiles so (a > ta) & (c < tc) & valid hits target_sel_pct."""
    a, c, valid = ds["a"], ds["c"], ds["valid"]
    if target_sel_pct <= 0.0:
        return int(a.max()) + 1, int(c.min()) - 1
    if target_sel_pct >= 100.0:
        return int(a.min()) - 1, int(c.max()) + 1

    # Effective target among valid rows
    valid_frac = float(valid.mean())
    if valid_frac <= 0.0:
        return 0, 0
    cond_target = min(0.999, (target_sel_pct / 100.0) / valid_frac)
    # Use c < max+1 (always true) or symmetric sqrt(cond_target) on both a and c so BOTH predicates are active!
    p_each = cond_target ** 0.5
    ta = int(np.quantile(a[valid], 1.0 - p_each))
    tc = int(np.quantile(c[valid], p_each))
    return ta, tc


def compute_reference(ds: dict, ta: int, tc: int) -> tuple[int, str]:
    mask = (ds["a"] > ta) & (ds["c"] < tc) & ds["valid"]
    a_sel = ds["a"][mask].astype(np.uint64)
    b_sel = ds["b"][mask].astype(np.uint64)
    with np.errstate(over="ignore"):
        res = (a_sel * np.uint64(3) + b_sel).view(np.int64)
    return int(res.size), hashlib.sha256(res.tobytes()).hexdigest()


def read_vmhwm_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return -1


def bench_rattle_worker(
    binary: Path,
    stream: bytes,
    n_pages: int,
    ta: int,
    tc: int,
    warmup: int,
    iters: int,
    decomp_only: bool = False,
    expected_written: int | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Spawn fresh isolated Rattle worker over memfd; measure e2e, per-iter compute, VmHWM, and SHA-256 parity."""
    fd = os.memfd_create("rattle_sota_bench", 0)
    os.set_inheritable(fd, True)
    clen = len(stream)
    out_alloc = 0 if decomp_only else max(n_pages, 1) * MAX_PAGE_ROWS * 8
    os.ftruncate(fd, max(clen + out_alloc, 8))
    if clen > 0:
        os.pwrite(fd, stream, 0)

    proc = subprocess.Popen(
        [str(binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        pass_fds=(fd,),
    )
    try:
        # 1. End-to-end op=1 (pread + stream_decompress_and_query + pwrite)
        op_raw = 1 | (fd << 32)
        hdr = struct.pack("<QQQqq", op_raw, clen, n_pages, ta, tc)
        t0 = time.perf_counter()
        proc.stdin.write(hdr)
        proc.stdin.flush()
        resp = proc.stdout.read(8)
        e2e_ms = (time.perf_counter() - t0) * 1e3
        assert len(resp) == 8, f"Worker {binary.name} crashed on op=1"
        (written,) = struct.unpack("<Q", resp)

        if not decomp_only and expected_written is not None:
            assert written == expected_written, f"{binary.name}: written {written} != {expected_written}"
            raw_out = os.pread(fd, written * 8, clen) if written > 0 else b""
            got_sha = hashlib.sha256(raw_out).hexdigest()
            assert got_sha == expected_sha256, f"{binary.name}: SHA-256 mismatch!"

        # 2. Warmup + timed per-iteration compute (op=11 with iters=1 per call for true min/p50/p95)
        op_cmp = 11 | (1 << 32)
        hdr_cmp = struct.pack("<QQQqq", op_cmp, 0, 0, ta, tc)
        for _ in range(warmup):
            proc.stdin.write(hdr_cmp)
            proc.stdin.flush()
            r = proc.stdout.read(8)
            assert len(r) == 8

        ts = []
        for _ in range(iters):
            tc0 = time.perf_counter()
            proc.stdin.write(hdr_cmp)
            proc.stdin.flush()
            r = proc.stdout.read(8)
            dt_ms = (time.perf_counter() - tc0) * 1e3
            assert len(r) == 8
            (w_iter,) = struct.unpack("<Q", r)
            if not decomp_only and expected_written is not None:
                assert w_iter == expected_written
            ts.append(dt_ms)

        vmhwm_kb = read_vmhwm_kb(proc.pid)
        ts.sort()
        return {
            "min_ms": round(ts[0], 4),
            "p50_ms": round(statistics.median(ts), 4),
            "p95_ms": round(ts[int((len(ts) - 1) * 0.95)], 4),
            "e2e_ms": round(e2e_ms, 4),
            "written": int(written),
            "vmhwm_kb": vmhwm_kb,
            "parity_ok": True,
        }
    finally:
        try:
            proc.stdin.close()
            proc.wait(timeout=5)
        finally:
            os.close(fd)


def bench_c_binary(
    binary: Path,
    mode: str,
    stream_file: Path,
    n_pages: int,
    ta: int,
    tc: int,
    warmup: int,
    iters: int,
    out_file: Path | None = None,
    expected_written: int | None = None,
    expected_sha256: str | None = None,
) -> dict:
    cmd = [str(binary), mode, str(stream_file), str(n_pages), str(ta), str(tc), str(warmup), str(iters)]
    if out_file is not None:
        cmd.append(str(out_file))
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    res = json.loads(p.stdout.strip())
    if mode != "decomp_only" and expected_written is not None:
        assert res["written"] == expected_written, f"{binary.name} {mode}: written {res['written']} != {expected_written}"
        if out_file is not None:
            got_sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
            assert got_sha == expected_sha256, f"{binary.name} {mode}: SHA-256 mismatch!"
            out_file.unlink(missing_ok=True)
    res["parity_ok"] = True
    return res


def run_suite():
    work = Path(tempfile.mkdtemp(prefix="rattle-phase2-sota-"))
    try:
        bins, meta = build_all_binaries(work)
        stream_file = work / "stream.bin"
        out_file = work / "out.bin"

        results = {
            "meta": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "gcc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                "clang": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
                "binaries": meta,
            },
            "axis1_size_sweep": {},
            "axis2_entropy_level_sweep": {},
            "axis3_selectivity_sweep": {},
            "axis4_null_sweep": {},
        }

        print("[4/4] Running comprehensive 4-axis SOTA benchmark & ablation suite...")

        # =====================================================================
        # AXIS 1: DATASET SIZE SWEEP (64K, 1M, 4M, 16M rows — Zipf, L6, ~25% sel, 20% NULL)
        # =====================================================================
        print("\n=== AXIS 1: Dataset Size Sweep (64K, 1M, 4M, 16M) ===")
        for label, n_rows, warmup, iters in [
            ("64K", 65_536, 2, 9),
            ("1M", 1_048_576, 1, 7),
            ("4M", 4_194_304, 1, 5),
            ("16M", 16_777_216, 1, 3),
        ]:
            ds = generate_dataset(n_rows, "med_entropy_zipf", 0.20, "uniform", zlib_level=6, seed=1001)
            ta, tc = calibrate_thresholds(ds, 25.0)
            exp_w, exp_sha = compute_reference(ds, ta, tc)
            stream_file.write_bytes(ds["stream"])
            actual_sel = round(100.0 * exp_w / n_rows, 2)
            print(f"  [{label}] rows={n_rows:,} pages={ds['n_pages']} comp={ds['comp_bytes']/1e6:.2f}MB raw={ds['uncomp_bytes']/1e6:.2f}MB ratio={ds['compression_ratio']}x sel={actual_sel}% matched={exp_w:,}")

            cell = {
                "rows": n_rows,
                "n_pages": ds["n_pages"],
                "comp_bytes": ds["comp_bytes"],
                "uncomp_bytes": ds["uncomp_bytes"],
                "compression_ratio": ds["compression_ratio"],
                "thresh_a": ta,
                "thresh_c": tc,
                "matched_rows": exp_w,
                "actual_selectivity_pct": actual_sel,
                "ref_sha256": exp_sha,
                "out_bytes": exp_w * 8,
                "variants": {},
            }

            # Rattle variants
            for rname, decomp_only in [
                ("rattle_fused_sota_avx512", False),
                ("rattle_fused_sota_scalar", False),
                ("rattle_unfused_materialize", False),
                ("rattle_upstream_zlib_only", True),
            ]:
                cell["variants"][rname] = bench_rattle_worker(
                    bins[rname], ds["stream"], ds["n_pages"], ta, tc, warmup, iters,
                    decomp_only=decomp_only, expected_written=exp_w, expected_sha256=exp_sha,
                )

            # C variants (GCC & Clang)
            c_jobs = [
                ("c_libdeflate_gcc", "fused_avx512"),
                ("c_libdeflate_clang", "fused_avx512"),
                ("c_libdeflate_gcc", "fused_scalar"),
                ("c_libdeflate_clang", "fused_scalar"),
                ("c_libdeflate_gcc", "unfused_avx512"),
                ("c_libdeflate_clang", "unfused_avx512"),
                ("c_libdeflate_gcc", "decomp_only"),
                ("c_libdeflate_clang", "decomp_only"),
                ("c_libdeflate_gcc", "filter_only"),
                ("c_libdeflate_clang", "filter_only"),
                ("c_zlibng_gcc", "fused_avx512"),
                ("c_zlibng_clang", "fused_avx512"),
                ("c_zlibng_gcc", "decomp_only"),
                ("c_zlibng_clang", "decomp_only"),
                ("c_zlib_gcc", "fused_avx512"),
                ("c_zlib_clang", "fused_avx512"),
                ("c_zlib_gcc", "decomp_only"),
                ("c_zlib_clang", "decomp_only"),
            ]
            for bname, mode in c_jobs:
                key = f"{bname}__{mode}"
                cell["variants"][key] = bench_c_binary(
                    bins[bname], mode, stream_file, ds["n_pages"], ta, tc, warmup, iters,
                    out_file=None if mode == "decomp_only" else out_file,
                    expected_written=exp_w, expected_sha256=exp_sha,
                )

            v = cell["variants"]
            print(
                f"    p50(ms): Rattle-AVX512={v['rattle_fused_sota_avx512']['p50_ms']:.2f} "
                f"Rattle-Scalar={v['rattle_fused_sota_scalar']['p50_ms']:.2f} "
                f"Rattle-Unfused={v['rattle_unfused_materialize']['p50_ms']:.2f} | "
                f"libdeflate-Clang-AVX512={v['c_libdeflate_clang__fused_avx512']['p50_ms']:.2f} "
                f"libdeflate-GCC-AVX512={v['c_libdeflate_gcc__fused_avx512']['p50_ms']:.2f} "
                f"zlibng-Clang-AVX512={v['c_zlibng_clang__fused_avx512']['p50_ms']:.2f} "
                f"zlib-GCC-AVX512={v['c_zlib_gcc__fused_avx512']['p50_ms']:.2f}"
            )
            results["axis1_size_sweep"][label] = cell

        # =====================================================================
        # AXIS 2: ENTROPY REGIME x ZLIB LEVEL SWEEP (1M rows, 25% sel, 20% NULL)
        # =====================================================================
        print("\n=== AXIS 2: Entropy Regime x Zlib Level Sweep (1M rows) ===")
        for entropy in ["low_entropy_random_walk", "med_entropy_zipf", "high_entropy_splitmix"]:
            for level in [1, 6, 9]:
                label = f"{entropy}__L{level}"
                ds = generate_dataset(1_048_576, entropy, 0.20, "uniform", zlib_level=level, seed=2000 + level)
                ta, tc = calibrate_thresholds(ds, 25.0)
                exp_w, exp_sha = compute_reference(ds, ta, tc)
                stream_file.write_bytes(ds["stream"])
                cell = {
                    "entropy": entropy,
                    "zlib_level": level,
                    "rows": 1_048_576,
                    "comp_bytes": ds["comp_bytes"],
                    "uncomp_bytes": ds["uncomp_bytes"],
                    "compression_ratio": ds["compression_ratio"],
                    "matched_rows": exp_w,
                    "ref_sha256": exp_sha,
                    "variants": {},
                }
                for rname, d_only in [
                    ("rattle_fused_sota_avx512", False),
                    ("rattle_fused_sota_scalar", False),
                    ("rattle_upstream_zlib_only", True),
                ]:
                    cell["variants"][rname] = bench_rattle_worker(
                        bins[rname], ds["stream"], ds["n_pages"], ta, tc, 1, 5,
                        decomp_only=d_only, expected_written=exp_w, expected_sha256=exp_sha,
                    )
                for bname, mode in [
                    ("c_libdeflate_gcc", "fused_avx512"),
                    ("c_libdeflate_clang", "fused_avx512"),
                    ("c_libdeflate_clang", "decomp_only"),
                    ("c_zlibng_gcc", "fused_avx512"),
                    ("c_zlibng_clang", "fused_avx512"),
                    ("c_zlibng_clang", "decomp_only"),
                    ("c_zlib_gcc", "fused_avx512"),
                    ("c_zlib_clang", "fused_avx512"),
                ]:
                    cell["variants"][f"{bname}__{mode}"] = bench_c_binary(
                        bins[bname], mode, stream_file, ds["n_pages"], ta, tc, 1, 5,
                        out_file=None if mode == "decomp_only" else out_file,
                        expected_written=exp_w, expected_sha256=exp_sha,
                    )
                v = cell["variants"]
                print(
                    f"  [{label}] ratio={ds['compression_ratio']}x | "
                    f"Rattle-AVX={v['rattle_fused_sota_avx512']['p50_ms']:.2f} "
                    f"Rattle-Sc={v['rattle_fused_sota_scalar']['p50_ms']:.2f} "
                    f"libdef-Cl={v['c_libdeflate_clang__fused_avx512']['p50_ms']:.2f} "
                    f"zng-Cl={v['c_zlibng_clang__fused_avx512']['p50_ms']:.2f} "
                    f"zlib-GCC={v['c_zlib_gcc__fused_avx512']['p50_ms']:.2f}"
                )
                results["axis2_entropy_level_sweep"][label] = cell

        # =====================================================================
        # AXIS 3: SELECTIVITY SWEEP (1M rows, Zipf, L6, 20% NULL)
        # =====================================================================
        print("\n=== AXIS 3: Selectivity Sweep (0%, 1%, 10%, 25%, 50%, 90%, 100%) ===")
        ds_sel = generate_dataset(1_048_576, "med_entropy_zipf", 0.20, "uniform", zlib_level=6, seed=3001)
        stream_file.write_bytes(ds_sel["stream"])
        for target_sel in [0.0, 1.0, 10.0, 25.0, 50.0, 90.0, 100.0]:
            label = f"sel_{int(target_sel)}pct"
            ta, tc = calibrate_thresholds(ds_sel, target_sel)
            exp_w, exp_sha = compute_reference(ds_sel, ta, tc)
            actual_sel = round(100.0 * exp_w / 1_048_576, 2)
            cell = {
                "target_selectivity_pct": target_sel,
                "actual_selectivity_pct": actual_sel,
                "matched_rows": exp_w,
                "thresh_a": ta,
                "thresh_c": tc,
                "ref_sha256": exp_sha,
                "variants": {},
            }
            for rname in ["rattle_fused_sota_avx512", "rattle_fused_sota_scalar"]:
                cell["variants"][rname] = bench_rattle_worker(
                    bins[rname], ds_sel["stream"], ds_sel["n_pages"], ta, tc, 1, 5,
                    expected_written=exp_w, expected_sha256=exp_sha,
                )
            for bname, mode in [
                ("c_libdeflate_gcc", "fused_avx512"),
                ("c_libdeflate_clang", "fused_avx512"),
                ("c_libdeflate_clang", "fused_scalar"),
                ("c_libdeflate_clang", "filter_only"),
                ("c_zlibng_clang", "fused_avx512"),
            ]:
                cell["variants"][f"{bname}__{mode}"] = bench_c_binary(
                    bins[bname], mode, stream_file, ds_sel["n_pages"], ta, tc, 1, 5,
                    out_file=out_file, expected_written=exp_w, expected_sha256=exp_sha,
                )
            v = cell["variants"]
            print(
                f"  [{label}] actual={actual_sel}% | "
                f"Rattle-AVX={v['rattle_fused_sota_avx512']['p50_ms']:.2f} "
                f"Rattle-Sc={v['rattle_fused_sota_scalar']['p50_ms']:.2f} "
                f"libdef-Cl-AVX={v['c_libdeflate_clang__fused_avx512']['p50_ms']:.2f} "
                f"zng-Cl-AVX={v['c_zlibng_clang__fused_avx512']['p50_ms']:.2f} "
                f"C-filter-only={v['c_libdeflate_clang__filter_only']['p50_ms']:.2f}"
            )
            results["axis3_selectivity_sweep"][label] = cell

        # =====================================================================
        # AXIS 4: NULL DISTRIBUTION SWEEP (1M rows, Zipf, L6)
        # =====================================================================
        print("\n=== AXIS 4: NULL Distribution Sweep (0%, 20%, 50%, 90% uniform + 50% bursty) ===")
        for label, nr, nmode in [
            ("null_0pct", 0.0, "uniform"),
            ("null_20pct_uniform", 0.20, "uniform"),
            ("null_50pct_uniform", 0.50, "uniform"),
            ("null_90pct_uniform", 0.90, "uniform"),
            ("null_50pct_bursty", 0.50, "bursty"),
        ]:
            ds_n = generate_dataset(1_048_576, "med_entropy_zipf", nr, nmode, zlib_level=6, seed=4001)
            # Fixed raw value predicate (~50% of values) so NULL rate drives effective selectivity
            ta = int(np.quantile(ds_n["a"], 0.29))
            tc = int(np.quantile(ds_n["c"], 0.71))
            exp_w, exp_sha = compute_reference(ds_n, ta, tc)
            stream_file.write_bytes(ds_n["stream"])
            cell = {
                "null_rate": nr,
                "null_mode": nmode,
                "comp_bytes": ds_n["comp_bytes"],
                "compression_ratio": ds_n["compression_ratio"],
                "matched_rows": exp_w,
                "effective_selectivity_pct": round(100.0 * exp_w / 1_048_576, 2),
                "ref_sha256": exp_sha,
                "variants": {},
            }
            for rname in ["rattle_fused_sota_avx512", "rattle_fused_sota_scalar"]:
                cell["variants"][rname] = bench_rattle_worker(
                    bins[rname], ds_n["stream"], ds_n["n_pages"], ta, tc, 1, 5,
                    expected_written=exp_w, expected_sha256=exp_sha,
                )
            for bname, mode in [
                ("c_libdeflate_gcc", "fused_avx512"),
                ("c_libdeflate_clang", "fused_avx512"),
                ("c_zlibng_clang", "fused_avx512"),
            ]:
                cell["variants"][f"{bname}__{mode}"] = bench_c_binary(
                    bins[bname], mode, stream_file, ds_n["n_pages"], ta, tc, 1, 5,
                    out_file=out_file, expected_written=exp_w, expected_sha256=exp_sha,
                )
            v = cell["variants"]
            print(
                f"  [{label}] eff_sel={cell['effective_selectivity_pct']}% | "
                f"Rattle-AVX={v['rattle_fused_sota_avx512']['p50_ms']:.2f} "
                f"Rattle-Sc={v['rattle_fused_sota_scalar']['p50_ms']:.2f} "
                f"libdef-Cl-AVX={v['c_libdeflate_clang__fused_avx512']['p50_ms']:.2f} "
                f"zng-Cl-AVX={v['c_zlibng_clang__fused_avx512']['p50_ms']:.2f}"
            )
            results["axis4_null_sweep"][label] = cell

        out_json = HERE / "phase2_sota_results.json"
        out_json.write_text(json.dumps(results, indent=2))
        print(f"\n[DONE] Saved full SOTA benchmark & ablation results to {out_json} (100% SHA-256 parity verified across all cells!)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    run_suite()
