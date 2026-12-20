#!/usr/bin/env python3
"""EXP-001 Matched CLI Benchmark: C libdeflate CLI & C zlib CLI vs Rattle CLI vs /bin/cat pipe floor.
Separates transport (process spawn + stdin/stdout pipe) from in-process decompression compute,
with warmup + min/p50/p95/stdev."""
import argparse
import json
import os
import random
import statistics
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
RESULTS = PHASE2 / "results"
DEFAULT_WORK = PHASE2 / "work" / "exp001"


def summarize(ms_list):
    s = sorted(ms_list)
    return {
        "min_ms": round(s[0], 3),
        "p50_ms": round(statistics.median(s), 3),
        "p95_ms": round(s[int(len(s) * 0.95)], 3),
        "stdev_ms": round(statistics.stdev(s), 3) if len(s) > 1 else 0.0,
        "runs": len(s),
    }


def ensure_default_datasets(data_dir: Path) -> None:
    """Generate deterministic ~10 MB datasets if not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261220)
    ev = data_dir / "events.ndjson"
    if not ev.exists():
        lines = []
        total = 0
        i = 0
        while total < 10_000_000:
            line = f'{{"ts":170000{i:04d},"user":"u{i % 5000}","event":"click","val":{rng.randint(0, 9999)}}}\n'
            lines.append(line)
            total += len(line)
            i += 1
        ev.write_text("".join(lines))
    csv_p = data_dir / "rows.csv"
    if not csv_p.exists():
        lines = ["id,a,b,c,tag\n"]
        total = len(lines[0])
        i = 0
        while total < 10_000_000:
            line = f"{i},{rng.randint(-500, 1000)},{rng.randint(-10000, 10000)},{rng.randint(-200, 2000)},t{i % 64}\n"
            lines.append(line)
            total += len(line)
            i += 1
        csv_p.write_text("".join(lines))
    rnd = data_dir / "random.bin"
    if not rnd.exists():
        rnd.write_bytes(rng.randbytes(10_000_000))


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
    ap = argparse.ArgumentParser(description="EXP-001 matched CLI decompression benchmark")
    ap.add_argument("--eval-dir", default=os.environ.get("RATTLE_EVAL_DIR"), help="Optional directory containing prebuilt Rattle zlib CLI binaries and data/")
    ap.add_argument("--data-dir", default=os.environ.get("RATTLE_EXP001_DATA_DIR"), help="Directory containing events.ndjson, rows.csv, random.bin (auto-generated under phase2/work/exp001/data if omitted)")
    ap.add_argument("--rattle-faster-bin", default=None, help="Optional path to zlib-faster-proved-decompress binary")
    ap.add_argument("--rattle-asm-bin", default=None, help="Optional path to zlib-assembly-proved-decompress binary")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir) if args.eval_dir else None
    if args.data_dir:
        data_dir = Path(args.data_dir)
    elif eval_dir and (eval_dir / "data").exists():
        data_dir = eval_dir / "data"
    else:
        data_dir = DEFAULT_WORK / "data"
        ensure_default_datasets(data_dir)

    rattle_bins = {
        "rattle_faster_proved_cli": Path(args.rattle_faster_bin) if args.rattle_faster_bin else (
            (eval_dir / "zlib-faster-proved-decompress") if eval_dir else (DEFAULT_WORK / "zlib-faster-proved-decompress")
        ),
        "rattle_assembly_proved_cli": Path(args.rattle_asm_bin) if args.rattle_asm_bin else (
            (eval_dir / "zlib-assembly-proved-decompress") if eval_dir else (DEFAULT_WORK / "zlib-assembly-proved-decompress")
        ),
    }

    with tempfile.TemporaryDirectory(prefix="rattle_exp001_cli_") as td:
        c_bin = Path(td) / "c_deflate_cli"
        subprocess.run(
            ["gcc", "-O3", "-march=native", str(HERE / "c_deflate_cli.c"), "-ldeflate", "-lz", "-o", str(c_bin)],
            check=True,
        )

        files = ["events.ndjson", "rows.csv", "random.bin"]
        report = {"warmup": 2, "iters": 9, "datasets": {}}

        for fname in files:
            raw_path = data_dir / fname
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
            for label, bp in rattle_bins.items():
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
