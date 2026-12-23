#!/usr/bin/env python3
"""Local Spark runner for Track 6 Categories A/B/C (host-box version).

Runs PySpark in local[T] with Arrow enabled (spark.sql.execution.arrow.pyspark.enabled).
Each Spark partition owns a contiguous logical-row range. Inside a partition the
deterministic SplitMix64 rows are generated with vectorized numpy (host/vec_common.py),
the predicate / projection is evaluated by Spark itself on an Arrow-backed Spark
DataFrame (Spark SQL expressions, executed by the JVM), survivors are collected back
through Arrow, and the exact digest / sum / min / max / idx_xor reduction is computed
in numpy. Partition accumulators are merged on the driver.

Timings reported:
  seconds            end-to-end inside the job (partition compute + collect + merge),
                     excluding SparkSession startup (reported separately)
  spark_compute_s    sum over partitions of generation + Spark SQL evaluation + Arrow round trip
  reduce_s           sum over partitions of the digest/aggregate reduction

Category A semantics: logical row i reads unique row (i % tile); the digest mixes the
logical index. Unique input volume for A is `tile` rows.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "host"))

CHUNK = 1_000_000


def run(n: int, category: str = "B", sel: int = 1250, threads: int | None = None,
        tile: int = 65536, partitions: int | None = None, spark=None) -> dict:
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        return {
            "engine": "pyspark",
            "available": False,
            "status": "PENDING_HOST_SPARK",
            "n_logical": n,
            "category": category,
        }
    import numpy as np
    from vec_common import VAcc, columns, mask_np, project_np, xor_reduce, digest_rows

    cat = category.upper()
    threads = threads or (os.cpu_count() or 1)
    own = spark is None
    t_start = time.perf_counter()
    if own:
        spark = (
            SparkSession.builder.master(f"local[{threads}]")
            .appName("rattle_trillion_row")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.sql.shuffle.partitions", str(threads))
            .config("spark.driver.memory", "4g")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.addPyFile(str(ROOT / "host" / "vec_common.py"))
    startup = time.perf_counter() - t_start
    sc = spark.sparkContext
    nparts = partitions or threads

    import pandas as pd
    from pyspark.sql import functions as F
    sess = spark

    def ranges():
        base = n // nparts
        rem = n % nparts
        out = []
        s0 = 0
        for i in range(nparts):
            e0 = s0 + base + (1 if i < rem else 0)
            out.append((s0, e0))
            s0 = e0
        return out

    def chunk_fn(task):
        import numpy as np
        p_start, p_end = task
        acc = VAcc()
        comp = 0.0
        red = 0.0
        pos = p_start
        while pos < p_end:
            m = min(CHUNK, p_end - pos)
            tc = time.perf_counter()
            logical = np.arange(pos, pos + m, dtype=np.uint64)
            value_rows = logical % np.uint64(tile) if cat == "A" else logical
            a, b, c, c32, valid = columns(value_rows)
            pdf = pd.DataFrame({"idx": logical.view(np.int64), "a": a, "b": b, "c": c,
                                "c32": c32, "valid": valid})
            sdf = sess.createDataFrame(pdf).repartition(threads)
            au = F.col("a").cast("decimal(20,0)")
            au = F.when(F.col("a") < 0, au + F.expr("CAST('" + str(2**64) + "' AS DECIMAL(20,0))")).otherwise(au)
            bu = F.col("b").cast("decimal(20,0)")
            bu = F.when(F.col("b") < 0, bu + F.expr("CAST('" + str(2**64) + "' AS DECIMAL(20,0))")).otherwise(bu)
            p_ab = ((au * 3 + bu) % F.expr("CAST('" + str(2**64) + "' AS DECIMAL(20,0))"))
            p_ab = F.when(p_ab >= F.expr("CAST('" + str(2**63) + "' AS DECIMAL(20,0))"), p_ab - F.expr("CAST('" + str(2**64) + "' AS DECIMAL(20,0))")).otherwise(p_ab).cast("long")
            if cat != "C":
                cond = (F.col("a") > 100) & (F.col("c") < 500) & F.col("valid")
                proj = p_ab
            else:
                cond = ((au % F.lit(10000)) < F.lit(sel)) & F.col("valid")
                # c32 is a SIGNED int32 (sext); a - c32 in unsigned 64-bit wrap.
                p_neg = au - F.col("c32").cast("decimal(20,0)")
                p_neg = F.when(p_neg < 0, p_neg + F.expr("CAST('" + str(2**64) + "' AS DECIMAL(20,0))")).otherwise(p_neg)
                p_neg = F.when(p_neg >= F.expr("CAST('" + str(2**63) + "' AS DECIMAL(20,0))"), p_neg - F.expr("CAST('" + str(2**64) + "' AS DECIMAL(20,0))")).otherwise(p_neg).cast("long")
                proj = F.when(F.col("a") > 0, p_ab).otherwise(p_neg)
            kept = sdf.filter(cond).select("idx", proj.alias("proj")).toPandas()
            comp += time.perf_counter() - tc
            tr = time.perf_counter()
            acc.rows_seen += m
            acc.idx_xor ^= xor_reduce(logical)
            if len(kept):
                k_idx = kept["idx"].to_numpy().view(np.uint64)
                k_proj = kept["proj"].to_numpy().astype(np.int64)
                acc.count += len(k_idx)
                acc.sum += int(k_proj.astype(object).sum())
                mn, mx = int(k_proj.min()), int(k_proj.max())
                acc.min_v = mn if acc.min_v is None else min(acc.min_v, mn)
                acc.max_v = mx if acc.max_v is None else max(acc.max_v, mx)
                acc.digest ^= xor_reduce(digest_rows(k_idx, k_proj))
            red += time.perf_counter() - tr
            pos += m
        return (p_start, p_end) + acc.as_tuple() + (comp, red)

    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=nparts) as ex:
        parts = list(ex.map(chunk_fn, ranges()))
    acc = VAcc()
    comp = red = 0.0
    covered = 0
    prev_end = 0
    coverage_ok = True
    for p in sorted(parts, key=lambda x: x[0]):
        ps, pe = p[0], p[1]
        if ps != prev_end:
            coverage_ok = False
        prev_end = pe
        covered += pe - ps
        acc.merge_tuple(p[2:9])
        comp += p[9]
        red += p[10]
    dt = time.perf_counter() - t0
    if own:
        spark.stop()
    d = acc.as_dict()
    n_unique = tile if cat == "A" else n
    d.update({
        "engine": "pyspark_local",
        "available": True,
        "status": "MEASURED",
        "category": cat,
        "n_logical": n,
        "n_unique": n_unique,
        "unique_bytes": n_unique * 24 + (n_unique + 7) // 8,
        "threads": threads,
        "partitions": nparts,
        "driver_streams": nparts,
        "seconds": dt,
        "logical_rows_per_sec": n / dt if dt else 0,
        "spark_session_startup_s": startup,
        "spark_compute_s_sum_streams": comp,
        "reduce_s_sum_streams": red,
        "partition_coverage_ok": coverage_ok and covered == n and prev_end == n,
        "arrow_enabled": True,
        "sel_threshold": sel,
    })
    return d


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--cat", default="B")
    ap.add_argument("--sel", type=int, default=1250)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tile", type=int, default=65536)
    args = ap.parse_args()
    r = run(args.n, args.cat, args.sel, args.threads, args.tile)
    print(json.dumps(r, indent=2, default=str))


if __name__ == "__main__":
    main()
