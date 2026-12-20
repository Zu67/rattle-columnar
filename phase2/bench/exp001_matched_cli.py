#!/usr/bin/env python3
"""EXP-001 Matched CLI Benchmark: C libdeflate CLI & C zlib CLI vs Rattle CLI vs /bin/cat pipe floor.
Separates transport (process spawn + stdin/stdout pipe) from in-process decompression compute,
with warmup + min/p50/p95/stdev."""
import json
import os
import statistics
import subprocess
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
RESULTS = PHASE2 / "results"
EVAL_DIR = Path(os.environ.get("RATTLE_EVAL_DIR", "/workspace/rattle-eval/out"))
DATA_DIR = EVAL_DIR / "data"


def summarize(ms_list):
    s = sorted(ms_list)
    return {
        "min_ms": round(s[0], 3),
        "p50_ms": round(statistics.median(s), 3),
        "p95_ms": round(s[int(len(s) * 0.95)], 3),
        "stdev_ms": round(statistics.stdev(s), 3) if len(s) > 1 else 0.0,
        "runs": len(s),
    }


def bench_cli(cmd, payload: bytes, expected: bytes, warmup=2, iters=9):
    wall_ms = []
    compute_ms = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        p = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        dt = (time.perf_counter() - t0) * 1e3
        assert p.stdout == expected, f"output mismatch for {cmd}"
        if i >= warmup:
            wall_ms.append(dt)
            err = p.stderr.decode("utf-8", errors="ignore").strip()
            for tok in err.split():
                if tok.startswith("compute_ms="):
                    compute_ms.append(float(tok.split("=")[1]))
    res = {"wall": summarize(wall_ms)}
    if compute_ms:
        res["compute"] = summarize(compute_ms)
    return res


def main():
    c_bin = Path("/tmp/rattle-exp001-cli/c_deflate_cli")
    c_bin.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gcc", "-O3", "-march=native", str(HERE / "c_deflate_cli.c"), "-ldeflate", "-lz", "-o", str(c_bin)],
        check=True,
    )

    files = ["events.ndjson", "rows.csv", "random.bin"]
    report = {"warmup": 2, "iters": 9, "datasets": {}}

    for fname in files:
        raw_path = DATA_DIR / fname
        if not raw_path.exists():
            continue
        raw = raw_path.read_bytes()
        comp = zlib.compress(raw, level=6)
        n = len(raw)

        ds = {
            "raw_bytes": n,
            "comp_bytes": len(comp),
            "cat_raw_pipe_floor": bench_cli(["/bin/cat"], raw, raw),
            "c_libdeflate_cli": bench_cli([str(c_bin), "ld", str(n)], comp, raw),
            "c_zlib_cli": bench_cli([str(c_bin), "zd", str(n)], comp, raw),
        }
        for label, bin_name in [
            ("rattle_faster_proved_cli", "zlib-faster-proved-decompress"),
            ("rattle_assembly_proved_cli", "zlib-assembly-proved-decompress"),
        ]:
            bp = EVAL_DIR / bin_name
            if bp.exists():
                ds[label] = bench_cli([str(bp)], comp, raw)

        report["datasets"][fname] = ds
        print(f"=== {fname} (raw={n/1e6:.2f} MB, comp={len(comp)/1e6:.2f} MB) ===")
        for k, v in ds.items():
            if isinstance(v, dict) and "wall" in v:
                w = v["wall"]
                c_str = f" | compute p50={v['compute']['p50_ms']:.2f} ms" if "compute" in v else ""
                print(f"  {k:30s} wall p50={w['p50_ms']:6.2f} ms (min={w['min_ms']:6.2f}, p95={w['p95_ms']:6.2f}, sd={w['stdev_ms']:5.2f}){c_str}")

    out_path = RESULTS / "exp001_matched_cli.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
