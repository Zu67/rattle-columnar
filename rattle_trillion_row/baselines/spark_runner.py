#!/usr/bin/env python3
"""Local Spark runner for Track 6 Category B/C.

If pyspark is missing, prints PENDING_HOST_SPARK and the exact host command.
On a host with pyspark, generates SplitMix64 rows via mapPartitions (no repeated buffer)
and reduces count/sum/min/max/digest associatively.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(n: int, category: str = "B", sel: int = 1250, threads: int | None = None) -> dict:
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        return {
            "engine": "pyspark",
            "available": False,
            "status": "PENDING_HOST_SPARK",
            "n_logical": n,
            "category": category,
            "host_command": f"python3 rattle_trillion_row/baselines/spark_runner.py --n {n} --cat {category} --sel {sel}",
        }

    from common import Acc, reduce_range  # local oracle merge after spark collect of partition Accs is too heavy
    import time

    spark = (
        SparkSession.builder.master(f"local[{threads or '*'}]")
        .appName("rattle_trillion_row")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    sc = spark.sparkContext

    def part_acc(iterator):
        from common import Acc, row_matches_ab, row_matches_c, row_proj_ab, row_proj_c, row_values
        acc = Acc()
        cat = category.upper()
        for i in iterator:
            a, b, c64, c32, bv = row_values(int(i))
            acc.see_row(int(i))
            if cat != "C":
                if row_matches_ab(a, c64, bv):
                    acc.update_surviving(int(i), row_proj_ab(a, b))
            else:
                if row_matches_c(a, bv, sel):
                    acc.update_surviving(int(i), row_proj_c(a, b, c32))
        yield (acc.count, str(acc.sum_i128), acc.min_v, acc.max_v, acc.digest, acc.idx_xor, acc.rows_seen)

    t0 = time.perf_counter()
    rdd = sc.range(0, n, 1, numSlices=max(4, (threads or 4)))
    parts = rdd.mapPartitions(part_acc).collect()
    acc = Acc()
    for count, s, mn, mx, dg, ix, rs in parts:
        other = Acc(count=count, sum_i128=int(s), min_v=mn, max_v=mx, digest=dg, idx_xor=ix, rows_seen=rs)
        acc = acc.merge(other)
    dt = time.perf_counter() - t0
    spark.stop()
    d = acc.as_dict()
    d.update({
        "engine": "pyspark",
        "available": True,
        "status": "MEASURED",
        "category": category,
        "n_logical": n,
        "seconds": dt,
        "logical_rows_per_sec": n / dt if dt else 0,
        "n_unique": n,
        "unique_bytes": n * 24 + (n + 7) // 8,
    })
    return d


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--cat", default="B")
    ap.add_argument("--sel", type=int, default=1250)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    r = run(args.n, args.cat, args.sel, args.threads)
    print(json.dumps(r, indent=2, default=str))
    if r.get("status") == "PENDING_HOST_SPARK":
        sys.exit(2)


if __name__ == "__main__":
    main()
