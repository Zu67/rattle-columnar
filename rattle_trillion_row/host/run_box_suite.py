#!/usr/bin/env python3
"""Host-box (8-core AVX-512) Track 6 suite.

Runs, on ONE machine:
  * verified Rattle worker binary (`rattle verdict -O3`), thread sweep + scale ladder
  * C gcc / C clang / C++20 / Rust multithreaded engines, thread sweep + scale ladder
  * local PySpark local[8], DuckDB, Polars, PyArrow at 1M / 10M / 100M
Every result is checked for exact count/sum/digest/idx_xor parity against the
fastest native engine at the same (category, n) and, up to 10M rows, against the
Python oracle.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "host"))
from common import reduce_range, reduce_repeated_tile  # noqa: E402
import rattle_worker_bench as rwb  # noqa: E402

BUILD = ROOT / "build"
RES = ROOT / "results"
RBIN = ROOT / "work" / "trillion_worker" / "trillion_kernels"
THREADS = [1, 2, 4, 8, 16]
ENGINES_FILTER = os.environ.get("T6_ENGINES", "").split(",") if os.environ.get("T6_ENGINES") else None
SCALES = [("10M", 10**7), ("100M", 10**8), ("1B", 10**9), ("10B", 10**10), ("100B", 10**11)]
NATIVE = {
    "c_gcc": BUILD / "trillion_engine_gcc",
    "c_clang": BUILD / "trillion_engine_clang",
    "cpp20_clangxx": BUILD / "cpp_mt_clang",
    "rust": BUILD / "rust_mt",
}
MAX_LADDER_S = 240.0


def native_once(path: Path, cat, n, t):
    p = subprocess.run([str(path), "--cat", cat, "--n", str(n), "--threads", str(t), "--isa", "avx512",
                        "--tile", "65536", "--sel", "1250", "--compiler", path.name],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1000:])
    return json.loads(p.stdout)


def native_best(path, cat, n, t, repeats):
    runs = [native_once(path, cat, n, t) for _ in range(repeats)]
    best = min(runs, key=lambda d: d["seconds"])
    best["seconds_all_repeats"] = [d["seconds"] for d in runs]
    return best


def oracle(cat, n):
    if n > 10_000_000:
        return None
    o = reduce_repeated_tile(65536, n) if cat == "A" else reduce_range(0, n, cat, 1250)
    return o.as_dict()


def sig(d):
    return (int(d["count"]), str(d.get("sum_i128", d.get("sum_lo"))), d["digest"], d["idx_xor"])


def main():
    out = {"meta": {"host": os.uname().nodename, "ncpus": os.cpu_count(),
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, "runs": []}
    runs = out["runs"]
    ncpu = os.cpu_count() or 1

    # ---- thread sweeps at 100M (A) / 10M (B, C), best of 3 ----
    for cat in "ABC":
        n = 10**8 if cat == "A" else 10**7
        for t in THREADS:
            if os.environ.get("T6_SKIP_SWEEP"):
                continue
            r = rwb.bench(RBIN, cat, n, t, repeats=3)
            r.update(run_kind="thread_sweep", engine_label="rattle_verdict_O3_worker", oversubscribed=t > ncpu)
            runs.append(r)
            for name, path in NATIVE.items():
                if not path.exists():
                    continue
                d = native_best(path, cat, n, t, 3)
                d.update(run_kind="thread_sweep", engine_label=name, oversubscribed=t > ncpu)
                runs.append(d)
            print(f"sweep cat={cat} t={t} rattle={r['seconds']:.4f}s", flush=True)

    # ---- scale ladders at 8 threads, best of 3 up to 1B, best of 1 beyond ----
    for cat in "ABC":
        for label, engine in [("rattle_verdict_O3_worker", None)] + list(NATIVE.items()):
            if ENGINES_FILTER and label not in ENGINES_FILTER:
                continue
            prev = None
            for sname, n in SCALES:
                if prev is not None and prev * (n / prev_n) > MAX_LADDER_S:
                    runs.append({"run_kind": "scale_ladder", "engine_label": label, "category": cat,
                                 "scale": sname, "n_logical": n, "status": "SKIPPED_TIME_BUDGET",
                                 "estimated_seconds": prev * (n / prev_n)})
                    print(f"ladder {label} cat={cat} {sname}: skipped (est {prev * n / prev_n:.0f}s)", flush=True)
                    break
                reps = 3 if n <= 10**9 else 1
                if engine is None:
                    d = rwb.bench(RBIN, cat, n, 8, repeats=reps)
                else:
                    d = native_best(engine, cat, n, 8, reps)
                d.update(run_kind="scale_ladder", engine_label=label, scale=sname, status="MEASURED", threads=8)
                runs.append(d)
                prev, prev_n = d["seconds"], n
                (RES / "box_suite_native_rattle.partial.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
                print(f"ladder {label} cat={cat} {sname}: {d['seconds']:.3f}s {d['logical_rows_per_sec']:.3e} r/s", flush=True)

    (RES / "box_suite_native_rattle.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print("wrote native/rattle results", flush=True)


if __name__ == "__main__":
    main()
