#!/usr/bin/env python3
"""Experiment 3B (F-012) Benchmark: Non-periodic signed int64 pages comparing
Python zlib->PyArrow vs Native Streaming C (zlib & libdeflate, 49.4 KB scratch)
vs Verified Rattle fused_zlib_stream (verdict -O3, 49.4 KB scratch),
with min/p50/p95/stdev, transport vs compute split, and like-for-like VmHWM."""
import argparse
import array
import json
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
RESULTS = PHASE2 / "results"
DEFAULT_WORKER = PHASE2 / "work" / "fused_zlib_stream" / "fused_zlib_stream"

PAGE_ROWS = 2048
COL_BYTES = PAGE_ROWS * 8
BM_BYTES = PAGE_ROWS // 8
PAGE_BYTES = COL_BYTES * 3 + BM_BYTES  # 49,408 bytes


def resolve_zlib_worker(cli_worker: str | None) -> Path:
    """Resolve fused_zlib_stream binary relative to this repo, auto-building if absent."""
    cand = cli_worker or os.environ.get("RATTLE_ZLIB_WORKER")
    worker = Path(cand) if cand else DEFAULT_WORKER
    if worker.exists():
        return worker
    sys.path.insert(0, str(PHASE2))
    import rattle_driver as d  # noqa: E402

    def _crate_dep(sub: str, name: str) -> dict:
        base = d.BAZEL_BIN / sub / name
        return {
            "rti": str(base.with_suffix(".rti")),
            "rtc": str(base.with_suffix(".rtc")),
            "rtb": str(base.with_suffix(".rtb")),
            "contracts": str(base.with_suffix(".contracts")),
            "theorem": str(base.with_suffix(".theorem")),
        }

    deps = [
        _crate_dep("examples/zlib/format", "format"),
        _crate_dep("examples/zlib/lemmas", "lemmas"),
        _crate_dep("examples/zlib/bytes", "bytes"),
        _crate_dep("examples/zlib/common", "common"),
        _crate_dep("examples/zlib/blocks", "blocks"),
        _crate_dep("examples/zlib/inflate", "inflate"),
        _crate_dep("examples/zlib/deflate", "deflate"),
        _crate_dep("examples/zlib/variants/assembly", "codec"),
        _crate_dep("third_party/adler2/checksum", "checksum"),
        _crate_dep("examples/zlib/zip", "zip"),
    ]
    res = d.verify_and_build_binary(
        "fused_zlib_stream",
        str(HERE / "fused_zlib_stream.rt"),
        str(worker.parent),
        deps=deps,
        proofs=[
            ("Invariants.antt", str(HERE / "fused_zlib_stream_inv.antt")),
            ("Lib.antt", str(HERE / "fused_zlib_stream_proof.antt")),
        ],
        processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        o3=True,
    )
    print("Built fused_zlib_stream (verdict -O3):", json.dumps(res["timings"]))
    return Path(res["binary"])


def summarize_ms(us_list):
    ms = sorted(x / 1000.0 for x in us_list)
    return {
        "min_ms": round(ms[0], 3),
        "p50_ms": round(statistics.median(ms), 3),
        "p95_ms": round(ms[int(len(ms) * 0.95)], 3),
        "stdev_ms": round(statistics.stdev(ms), 3) if len(ms) > 1 else 0.0,
        "runs": len(ms),
    }


def make_nonperiodic_pages(n_pages: int, seed: int = 42):
    # Non-periodic signed int64 values including negatives (~16% selectivity)
    # Generated via SplitMix64 per row (no repeating 4096-row tiles or 8-page cycles).
    pages_comp = []
    stream = bytearray()
    s1 = (seed * 0x9E3779B97F4A7C15 + 1) & 0xFFFFFFFFFFFFFFFF
    s2 = (seed * 0xBF58476D1CE4E5B9 + 3) & 0xFFFFFFFFFFFFFFFF
    s3 = (seed * 0x94D049BB133111EB + 5) & 0xFFFFFFFFFFFFFFFF
    s4 = (seed * 0xD6E8FEB86659FD93 + 7) & 0xFFFFFFFFFFFFFFFF
    M = 0xFFFFFFFFFFFFFFFF
    for _ in range(n_pages):
        aa = array.array("q")
        bb = array.array("q")
        cc = array.array("q")
        bv = bytearray(BM_BYTES)
        for i in range(PAGE_ROWS):
            s1 = (s1 + 0x9E3779B97F4A7C15) & M
            z1 = ((s1 ^ (s1 >> 30)) * 0xBF58476D1CE4E5B9) & M
            z1 = ((z1 ^ (z1 >> 27)) * 0x94D049BB133111EB) & M
            aa.append(((z1 ^ (z1 >> 31)) % 700) - 200)

            s2 = (s2 + 0x9E3779B97F4A7C15) & M
            z2 = ((s2 ^ (s2 >> 30)) * 0xBF58476D1CE4E5B9) & M
            z2 = ((z2 ^ (z2 >> 27)) * 0x94D049BB133111EB) & M
            bb.append(((z2 ^ (z2 >> 31)) % 20000) - 10000)

            s3 = (s3 + 0x9E3779B97F4A7C15) & M
            z3 = ((s3 ^ (s3 >> 30)) * 0xBF58476D1CE4E5B9) & M
            z3 = ((z3 ^ (z3 >> 27)) * 0x94D049BB133111EB) & M
            cc.append(((z3 ^ (z3 >> 31)) % 2000) - 200)

            s4 = (s4 + 0x9E3779B97F4A7C15) & M
            z4 = ((s4 ^ (s4 >> 30)) * 0xBF58476D1CE4E5B9) & M
            if ((z4 ^ (z4 >> 31)) % 5) != 0:
                bv[i >> 3] |= (1 << (i & 7))
        raw_page = aa.tobytes() + bb.tobytes() + cc.tobytes() + bytes(bv)
        cp = zlib.compress(raw_page, level=6)
        pages_comp.append(cp)
        stream += struct.pack("<I", len(cp)) + cp
    return bytes(stream), pages_comp


def read_vmhwm_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except Exception:
        pass
    return -1


def run_scale(c_bin: Path, zlib_worker: Path, n_pages: int, warmup: int = 2, iters: int = 7):
    n = n_pages * PAGE_ROWS
    uncomp_total = n_pages * PAGE_BYTES
    stream, pages_comp = make_nonperiodic_pages(n_pages, seed=42 + n_pages)
    comp_total = len(stream)

    # 1. Python zlib -> PyArrow
    def py_zlib_pyarrow():
        a_p, b_p, c_p, bv_p = [], [], [], []
        for cp in pages_comp:
            raw = zlib.decompress(cp)
            a_p.append(raw[:COL_BYTES])
            b_p.append(raw[COL_BYTES:COL_BYTES * 2])
            c_p.append(raw[COL_BYTES * 2:COL_BYTES * 3])
            bv_p.append(raw[COL_BYTES * 3:])
        pa_a = pa.Array.from_buffers(pa.int64(), n, [None, pa.py_buffer(b"".join(a_p))])
        pa_b = pa.Array.from_buffers(pa.int64(), n, [pa.py_buffer(b"".join(bv_p)), pa.py_buffer(b"".join(b_p))])
        pa_c = pa.Array.from_buffers(pa.int64(), n, [None, pa.py_buffer(b"".join(c_p))])
        mask = pc.and_(pc.and_(pc.greater(pa_a, 100), pc.is_valid(pa_b)), pc.less(pa_c, 500))
        return pc.add(pc.multiply(pc.filter(pa_a, mask), 3), pc.filter(pa_b, mask))

    pa_us = []
    ref_arr = None
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        ref_arr = py_zlib_pyarrow()
        dt = (time.perf_counter() - t0) * 1e6
        if i >= warmup:
            pa_us.append(dt)
    ref_len = len(ref_arr)
    ref_bytes = bytes(ref_arr.buffers()[1])[:ref_len * 8]

    # 2 & 3. Native Streaming C (zlib and libdeflate) — standalone VmHWM from /proc/self/status
    c_results = {}
    with tempfile.TemporaryDirectory(prefix="stream3b_") as td:
        sp = Path(td) / "stream.bin"
        sp.write_bytes(stream)
        for mode in ("zlib", "libdeflate"):
            op = Path(td) / f"out_{mode}.bin"
            p = subprocess.run(
                [str(c_bin), mode, str(sp), str(n_pages), str(warmup), str(iters), str(op)],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(p.stdout)
            got_bytes = op.read_bytes()
            assert data["written"] == ref_len and got_bytes == ref_bytes, f"C {mode} mismatch!"
            c_results[mode] = {
                "total": summarize_ms([r["total_us"] for r in data["runs"]]),
                "decomp": summarize_ms([r["decomp_us"] for r in data["runs"]]),
                "filter_project": summarize_ms([r["filter_us"] for r in data["runs"]]),
                "peak_rss_kb": data["peak_rss_kb"],
                "peak_rss_metric": data.get("peak_rss_metric", "VmHWM"),
            }

    # 4. Verified Rattle fused_zlib_stream (verdict -O3) — standalone VmHWM from /proc/<pid>/status
    memfd = os.memfd_create("rattle_zlib_f012")
    os.ftruncate(memfd, comp_total + n * 8)
    os.pwrite(memfd, stream, 0)
    proc = subprocess.Popen([str(zlib_worker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(memfd,))

    def wcall(op: int, arg2: int):
        proc.stdin.write(struct.pack("<QQQ", (arg2 << 32) | op, comp_total, n_pages))
        proc.stdin.flush()
        return struct.unpack("<Q", proc.stdout.read(8))[0]

    e2e_us = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        written = wcall(1, memfd)
        dt = (time.perf_counter() - t0) * 1e6
        if i == 0:
            got = os.pread(memfd, written * 8, comp_total)
            assert written == ref_len and got == ref_bytes, f"Rattle 3B mismatch: {written} vs {ref_len}"
        if i >= warmup:
            e2e_us.append(dt)

    comp_us = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        w2 = wcall(11, 1)
        dt = (time.perf_counter() - t0) * 1e6
        assert w2 == ref_len
        if i >= warmup:
            comp_us.append(dt)

    worker_rss_kb = read_vmhwm_kb(proc.pid)
    proc.stdin.close()
    proc.wait()
    os.close(memfd)

    return {
        "rows": n,
        "n_pages": n_pages,
        "comp_bytes": comp_total,
        "uncomp_bytes": uncomp_total,
        "matched_rows": ref_len,
        "selectivity_pct": round(100.0 * ref_len / n, 2),
        "py_zlib_pyarrow": summarize_ms(pa_us),
        "c_stream_zlib": c_results["zlib"],
        "c_stream_libdeflate": c_results["libdeflate"],
        "rattle_verdict_e2e": summarize_ms(e2e_us),
        "rattle_verdict_compute": summarize_ms(comp_us),
        "rattle_worker_peak_rss_kb": worker_rss_kb,
        "rattle_worker_peak_rss_metric": "VmHWM",
    }


def main():
    ap = argparse.ArgumentParser(description="Experiment 3B streaming C vs Rattle benchmark (like-for-like VmHWM)")
    ap.add_argument("--zlib-worker", default=None, help="Path to fused_zlib_stream binary (defaults to phase2/work/fused_zlib_stream/fused_zlib_stream, auto-built if missing)")
    args = ap.parse_args()

    zlib_worker = resolve_zlib_worker(args.zlib_worker)
    with tempfile.TemporaryDirectory(prefix="rattle_3b_c_") as td:
        c_bin = Path(td) / "stream_c_baseline"
        subprocess.run(
            ["gcc", "-O3", "-march=native", str(HERE / "stream_c_baseline.c"), "-ldeflate", "-lz", "-o", str(c_bin)],
            check=True,
        )
        out = {"non_periodic_signed": True, "rss_metric": "proc_status_VmHWM", "scales": {}}
        for label, n_pages in [("1M", 512), ("4M", 2048)]:
            res = run_scale(c_bin, zlib_worker, n_pages)
            out["scales"][label] = res
            print(f"=== 3B Non-Periodic {label} ({res['rows']} rows, sel={res['selectivity_pct']}%, comp={res['comp_bytes']/1e6:.2f}MB) ===")
            print(f"  Python zlib -> PyArrow : p50={res['py_zlib_pyarrow']['p50_ms']:7.2f} ms (sd={res['py_zlib_pyarrow']['stdev_ms']:.2f})")
            print(f"  C stream zlib          : p50={res['c_stream_zlib']['total']['p50_ms']:7.2f} ms (decomp={res['c_stream_zlib']['decomp']['p50_ms']:.2f}, filter={res['c_stream_zlib']['filter_project']['p50_ms']:.2f}, VmHWM={res['c_stream_zlib']['peak_rss_kb']} KB)")
            print(f"  C stream libdeflate    : p50={res['c_stream_libdeflate']['total']['p50_ms']:7.2f} ms (decomp={res['c_stream_libdeflate']['decomp']['p50_ms']:.2f}, filter={res['c_stream_libdeflate']['filter_project']['p50_ms']:.2f}, VmHWM={res['c_stream_libdeflate']['peak_rss_kb']} KB)")
            print(f"  Rattle verdict e2e     : p50={res['rattle_verdict_e2e']['p50_ms']:7.2f} ms (sd={res['rattle_verdict_e2e']['stdev_ms']:.2f})")
            print(f"  Rattle verdict compute : p50={res['rattle_verdict_compute']['p50_ms']:7.2f} ms (sd={res['rattle_verdict_compute']['stdev_ms']:.2f}, worker VmHWM={res['rattle_worker_peak_rss_kb']} KB)")

    out_path = RESULTS / "fused_zlib_streaming_c_bench.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
