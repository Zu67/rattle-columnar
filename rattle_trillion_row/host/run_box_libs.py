#!/usr/bin/env python3
"""Spark / DuckDB / Polars / PyArrow at 1M, 10M, 100M on the host box (8 threads)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "host"))
sys.path.insert(0, str(ROOT / "baselines"))

which = sys.argv[1]
out = []
sizes = [1_000_000, 10_000_000, 100_000_000]
if which == "spark":
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from spark_runner import run as spark_run
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[8]").appName("rattle_trillion_row")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.driver.memory", "4g").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.addPyFile(str(ROOT / "host" / "vec_common.py"))
    spark_run(1_000_000, "B", 1250, 8, spark=spark)  # warmup (JVM/codegen)
    for cat in "ABC":
        for n in sizes:
            best = None
            runs = []
            for _ in range(2):
                r = spark_run(n, cat, 1250, 8, spark=spark)
                runs.append(r["seconds"])
                if best is None or r["seconds"] < best["seconds"]:
                    best = r
            best["seconds_all_repeats"] = runs
            best["engine_label"] = "pyspark_local8"
            best["run_kind"] = "library_baseline"
            out.append(best)
            print(f"spark cat={cat} n={n}: {best['seconds']:.3f}s {best['logical_rows_per_sec']:.3e} r/s count={best['count']} digest={best['digest']}", flush=True)
    spark.stop()
else:
    from lib_baselines_mt import run as lib_run
    for eng in which.split(","):
        for cat in "ABC":
            for n in sizes:
                best = None
                runs = []
                for _ in range(3):
                    r = lib_run(eng, n, cat, 8)
                    runs.append(r["seconds"])
                    if best is None or r["seconds"] < best["seconds"]:
                        best = r
                best["seconds_all_repeats"] = runs
                best["engine_label"] = eng
                best["run_kind"] = "library_baseline"
                out.append(best)
                print(f"{eng} cat={cat} n={n}: {best['seconds']:.3f}s {best['logical_rows_per_sec']:.3e} r/s count={best['count']} digest={best['digest']}", flush=True)
(ROOT / "results" / f"box_libs_{which.replace(',', '_')}.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
