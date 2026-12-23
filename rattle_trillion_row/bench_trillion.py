#!/usr/bin/env python3
"""Progressive trillion-row benchmark: Categories A/B/C, thread sweep, baselines.

Never conflates logical rows with unique input volume. Never presents an
extrapolation as a measured 1T run (label EXTRAPOLATED_FROM_<N>).
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))

SCALES = [
    ("10M", 10_000_000),
    ("100M", 100_000_000),
    ("1B", 1_000_000_000),
    ("10B", 10_000_000_000),
    ("100B", 100_000_000_000),
    ("1T", 1_000_000_000_000),
]
THREADS = [1, 2, 4, 8, 16]
FAST_1T_S = 300.0
MAX_RUN_S = 600.0
SEL = {"C": 1250}


def ensure_build():
    from build import compile_all
    compile_all()


def run_json(cmd: list[str], timeout: float | None = None) -> dict:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        return {"error": p.stderr[-2000:], "stdout": p.stdout[-2000:], "cmd": cmd, "returncode": p.returncode, "wall_s": wall}
    try:
        d = json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"error": "json", "stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:], "cmd": cmd, "wall_s": wall}
    d["wall_s_wrapper"] = wall
    d["stderr_sink"] = p.stderr.strip()
    return d


def engine_cmd(bin_path: str, cat: str, n: int, threads: int, isa: str = "avx512", **kw) -> list[str]:
    cmd = [bin_path, "--cat", cat, "--n", str(n), "--threads", str(threads), "--isa", isa]
    for k, v in kw.items():
        cmd += [f"--{k}", str(v)]
    return cmd


def should_stop(prev_n: int, prev_s: float, next_n: int) -> tuple[bool, float]:
    if prev_s <= 0:
        return False, 0.0
    est = prev_s * (next_n / prev_n)
    return est > MAX_RUN_S, est


def label_oversub(threads: int, ncpus: int) -> bool:
    return threads > ncpus


def run_category(cat: str, bin_path: str, ncpus: int, isa: str = "avx512") -> list[dict]:
    rows = []
    # Thread sweep at 100M (or 10M for slow cats after first timing)
    sweep_n = 100_000_000 if cat == "A" else 10_000_000
    print(f"\n=== Category {cat} thread sweep n={sweep_n} ===", flush=True)
    for t in THREADS:
        d = run_json(engine_cmd(bin_path, cat, sweep_n, t, isa, tile=65536, sel=SEL.get(cat, 1250)))
        d["run_kind"] = "thread_sweep"
        d["oversubscribed"] = label_oversub(t, ncpus)
        rows.append(d)
        print(f"  threads={t} oversub={d['oversubscribed']} sec={d.get('seconds')} rps={d.get('logical_rows_per_sec')}", flush=True)

    print(f"=== Category {cat} scale ladder threads={min(4, ncpus)} ===", flush=True)
    t = min(4, ncpus)
    prev_n, prev_s = None, None
    last_measured = None
    for name, n in SCALES:
        if prev_n and prev_s:
            stop, est = should_stop(prev_n, prev_s, n)
            if stop or (name == "1T" and est > FAST_1T_S):
                extra = {
                    "category": cat,
                    "scale": name,
                    "n_logical": n,
                    "status": f"EXTRAPOLATED_FROM_{last_measured['scale']}",
                    "measured": False,
                    "source_n": last_measured["n_logical"],
                    "source_seconds": last_measured.get("seconds"),
                    "source_rps": last_measured.get("logical_rows_per_sec"),
                    "estimated_seconds": est,
                    "note": "NOT a measured 1T (or this scale) run. Linear extrapolation from the last clean measured point.",
                    "threads": t,
                    "isa_effective": last_measured.get("isa_effective"),
                    "n_unique_if_B_or_C": n if cat != "A" else last_measured.get("n_unique"),
                }
                rows.append(extra)
                print(f"  {name}: EXTRAPOLATED_FROM_{last_measured['scale']} est={est:.1f}s", flush=True)
                continue
        d = run_json(engine_cmd(bin_path, cat, n, t, isa, tile=65536, sel=SEL.get(cat, 1250)), timeout=MAX_RUN_S + 30)
        d["run_kind"] = "scale_ladder"
        d["scale"] = name
        d["measured"] = "error" not in d
        d["status"] = "MEASURED" if d["measured"] else "FAILED"
        rows.append(d)
        if d["measured"]:
            prev_n, prev_s = n, float(d["seconds"])
            last_measured = d
            print(f"  {name}: MEASURED sec={d['seconds']:.4f} rps={d['logical_rows_per_sec']:.3e} unique={d['n_unique']}", flush=True)
        else:
            print(f"  {name}: FAILED {d.get('error', '')[:200]}", flush=True)
            break
    return rows


def run_baselines(ncpus: int) -> list[dict]:
    rows = []
    n = 10_000_000
    t = min(4, ncpus)
    bins = [
        ("c_gcc", str(BUILD / "trillion_engine_gcc"), ["--compiler", "gcc"]),
        ("c_clang", str(BUILD / "trillion_engine_clang"), ["--compiler", "clang"]),
        ("cpp20_gxx", str(BUILD / "cpp_mt"), ["--compiler", "g++"]),
        ("rustc", str(BUILD / "rust_mt"), []),
    ]
    for cat in ("A", "B", "C"):
        for name, path, extra in bins:
            if not Path(path).exists():
                rows.append({"engine": name, "available": False, "category": cat})
                continue
            cmd = [path, "--cat", cat, "--n", str(n), "--threads", str(t), "--isa", "avx512", "--tile", "65536", "--sel", "1250"] + extra
            print(f"baseline {name} cat={cat} n={n}", flush=True)
            d = run_json(cmd)
            d["baseline_name"] = name
            d["run_kind"] = "baseline_10M"
            rows.append(d)
    # Python libraries at 1M (generation in Python is the bottleneck; honest)
    try:
        from baselines.python_baselines import run_duckdb, run_polars, run_pyarrow, run_spark
        for fn, tag in ((run_pyarrow, "pyarrow"), (run_polars, "polars"), (run_duckdb, "duckdb"), (run_spark, "pyspark")):
            print(f"baseline {tag} cat=B n=1000000", flush=True)
            r = fn(1_000_000, "B", 1250)
            r["run_kind"] = "baseline_1M_python"
            r["baseline_name"] = tag
            rows.append(r)
    except Exception as e:
        rows.append({"engine": "python_libs", "error": repr(e)})
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()})


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ensure_build()
    ncpus = os.cpu_count() or 1
    bin_path = str(BUILD / "trillion_engine_gcc")
    all_rows = []
    meta = {"ncpus": ncpus, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    for cat in ("A", "B", "C"):
        all_rows.extend(run_category(cat, bin_path, ncpus))
    all_rows.extend(run_baselines(ncpus))

    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload = {"meta": meta, "runs": all_rows}
    (RESULTS / "bench_trillion.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    write_csv(all_rows, RESULTS / "bench_trillion.csv")
    print("wrote", RESULTS / "bench_trillion.json")

    from scaling_chart import write_svg
    write_svg(payload, ROOT / "scaling_chart.svg")
    print("wrote", ROOT / "scaling_chart.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
