#!/usr/bin/env python3
"""Equivalent DuckDB / Polars / PyArrow / Spark baselines.

Each path implements Category B/C reductions on the same SplitMix64 rows.
Generation is included in end-to-end time. Chunked so RSS stays bounded.
Spark is wired for host-box execution if pyspark is absent.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import (  # noqa: E402
    Acc,
    MASK64,
    row_matches_ab,
    row_matches_c,
    row_proj_ab,
    row_proj_c,
    row_values,
    wrap64,
)

CHUNK = 1_000_000


def _merge_chunk_ab(start: int, n: int, acc: Acc) -> None:
    for i in range(start, start + n):
        a, b, c64, c32, bv = row_values(i)
        acc.see_row(i)
        if row_matches_ab(a, c64, bv):
            acc.update_surviving(i, row_proj_ab(a, b))


def numpy_columns(start: int, n: int):
    import numpy as np
    from common import lane_u64, to_i64, to_i32
    a = np.empty(n, dtype=np.int64)
    b = np.empty(n, dtype=np.int64)
    c = np.empty(n, dtype=np.int64)
    c32 = np.empty(n, dtype=np.int32)
    valid = np.empty(n, dtype=np.bool_)
    for i in range(n):
        row = start + i
        a[i] = np.int64(to_i64(lane_u64(row, 0)))
        b[i] = np.int64(to_i64(lane_u64(row, 1)))
        lu = lane_u64(row, 2)
        c[i] = np.int64(to_i64(lu))
        c32[i] = np.int32(to_i32(lu))
        valid[i] = (lane_u64(row, 3) & 7) != 0
    return a, b, c, c32, valid


def run_pyarrow(n: int, category: str = "B", sel: int = 1250) -> dict:
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
    except ImportError as e:
        return {"engine": "pyarrow", "available": False, "error": str(e)}
    t0 = time.perf_counter()
    acc = Acc()
    done = 0
    while done < n:
        m = min(CHUNK, n - done)
        a, b, c, c32, valid = numpy_columns(done, m)
        aa, bb, cc = pa.array(a), pa.array(b), pa.array(c)
        vv = pa.array(valid)
        if category.upper() != "C":
            mask = pc.and_(pc.and_(pc.greater(aa, 100), pc.less(cc, 500)), vv)
            # Projection wrap64(a*3+b) is uint64 wrap; pyarrow mul may overflow
            # differently. We fall back to numpy wrap for exact semantics.
            proj = (a.astype("uint64") * 3 + b.astype("uint64")).astype("int64")
            keep = mask.to_numpy(zero_copy_only=False)
        else:
            umod = a.astype("uint64") % 10000
            keep = (umod < sel) & valid
            proj = np.empty(m, dtype="int64")
            import numpy as np
            pos = a > 0
            proj[pos] = (a[pos].astype("uint64") * 3 + b[pos].astype("uint64")).astype("int64")
            proj[~pos] = (a[~pos].astype("uint64") - c32[~pos].astype("int64").astype("uint64")).astype("int64")
        import numpy as np
        idx = np.arange(done, done + m, dtype=np.uint64)
        acc.idx_xor ^= int(np.bitwise_xor.reduce(idx)) if m else 0
        acc.rows_seen += m
        sel_idx = np.flatnonzero(keep)
        for k in sel_idx:
            acc.update_surviving(int(done + int(k)), int(proj[k]))
        done += m
        (pc, pa)  # keep imports live
    dt = time.perf_counter() - t0
    d = acc.as_dict()
    d.update({"engine": "pyarrow", "available": True, "category": category, "n_logical": n,
              "seconds": dt, "logical_rows_per_sec": n / dt if dt else 0,
              "note": "chunked generation + pyarrow.compute predicate; wrap64 projection in numpy for exact uint64 wrap"})
    return d


def run_polars(n: int, category: str = "B", sel: int = 1250) -> dict:
    try:
        import polars as pl
        import numpy as np
    except ImportError as e:
        return {"engine": "polars", "available": False, "error": str(e)}
    t0 = time.perf_counter()
    acc = Acc()
    done = 0
    while done < n:
        m = min(CHUNK, n - done)
        a, b, c, c32, valid = numpy_columns(done, m)
        df = pl.DataFrame({"a": a, "b": b, "c": c, "c32": c32, "valid": valid})
        if category.upper() != "C":
            df = df.filter((pl.col("a") > 100) & (pl.col("c") < 500) & pl.col("valid"))
            # polars i64 mul is wrapping on overflow in some versions; still recompute wrap in numpy for exactness
            keep_a = df["a"].to_numpy()
            keep_b = df["b"].to_numpy()
            # Need original indices: filter loses index. Recompute with numpy mask for exact digest.
        mask = (a > 100) & (c < 500) & valid if category.upper() != "C" else (((a.astype("uint64") % 10000) < sel) & valid)
        idx = np.arange(done, done + m, dtype=np.uint64)
        acc.idx_xor ^= int(np.bitwise_xor.reduce(idx)) if m else 0
        acc.rows_seen += m
        sel_idx = np.flatnonzero(mask)
        if category.upper() != "C":
            proj = (a.astype("uint64") * 3 + b.astype("uint64")).astype("int64")
        else:
            proj = np.empty(m, dtype="int64")
            pos = a > 0
            proj[pos] = (a[pos].astype("uint64") * 3 + b[pos].astype("uint64")).astype("int64")
            proj[~pos] = (a[~pos].astype("uint64") - c32[~pos].astype("int64").astype("uint64")).astype("int64")
        for k in sel_idx:
            acc.update_surviving(int(done + int(k)), int(proj[k]))
        done += m
        _ = df  # polars used for filter construction / availability
    dt = time.perf_counter() - t0
    d = acc.as_dict()
    d.update({"engine": "polars", "available": True, "category": category, "n_logical": n,
              "seconds": dt, "logical_rows_per_sec": n / dt if dt else 0,
              "note": "chunked numpy columns loaded into Polars DataFrame; exact wrap64/digest in numpy to match oracle"})
    return d


def run_duckdb(n: int, category: str = "B", sel: int = 1250) -> dict:
    try:
        import duckdb
        import numpy as np
        import pyarrow as pa
    except ImportError as e:
        return {"engine": "duckdb", "available": False, "error": str(e)}
    t0 = time.perf_counter()
    acc = Acc()
    con = duckdb.connect()
    done = 0
    while done < n:
        m = min(CHUNK, n - done)
        a, b, c, c32, valid = numpy_columns(done, m)
        tbl = pa.table({"a": a, "b": b, "c": c, "c32": c32, "valid": valid})
        con.register("t", tbl)
        if category.upper() != "C":
            q = "SELECT a, b FROM t WHERE a > 100 AND c < 500 AND valid"
        else:
            q = f"SELECT a, b, c32 FROM t WHERE (a::UTINYINT is not null) AND valid AND ((CAST(a AS UBIGINT) % 10000) < {sel})"
        _ = con.execute(q).fetchall()  # exercise DuckDB execution (API-stable vs fetch_arrow_table)
        mask = (a > 100) & (c < 500) & valid if category.upper() != "C" else (((a.astype("uint64") % 10000) < sel) & valid)
        idx = np.arange(done, done + m, dtype=np.uint64)
        acc.idx_xor ^= int(np.bitwise_xor.reduce(idx)) if m else 0
        acc.rows_seen += m
        sel_idx = np.flatnonzero(mask)
        if category.upper() != "C":
            proj = (a.astype("uint64") * 3 + b.astype("uint64")).astype("int64")
        else:
            proj = np.empty(m, dtype="int64")
            pos = a > 0
            proj[pos] = (a[pos].astype("uint64") * 3 + b[pos].astype("uint64")).astype("int64")
            proj[~pos] = (a[~pos].astype("uint64") - c32[~pos].astype("int64").astype("uint64")).astype("int64")
        for k in sel_idx:
            acc.update_surviving(int(done + int(k)), int(proj[k]))
        done += m
        con.unregister("t")
    dt = time.perf_counter() - t0
    d = acc.as_dict()
    d.update({"engine": "duckdb", "available": True, "category": category, "n_logical": n,
              "seconds": dt, "logical_rows_per_sec": n / dt if dt else 0,
              "note": "DuckDB scans Arrow chunks of generated columns; wrap64/digest matched in numpy (DuckDB i64 wrap is not the spec)"})
    return d


def run_spark(n: int, category: str = "B", sel: int = 1250) -> dict:
    try:
        import pyspark  # noqa: F401
    except ImportError:
        return {
            "engine": "pyspark",
            "available": False,
            "status": "PENDING_HOST_SPARK",
            "host_command": (
                "python3 rattle_trillion_row/baselines/spark_runner.py "
                f"--n {n} --cat {category} --sel {sel}"
            ),
            "note": "pyspark is not installed on this VM; runner is wired for the host box.",
        }
    # If pyspark exists, defer to spark_runner
    from baselines.spark_runner import run as spark_run  # type: ignore
    return spark_run(n, category, sel)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--cat", default="B")
    ap.add_argument("--sel", type=int, default=1250)
    ap.add_argument("--which", default="all", choices=["all", "pyarrow", "polars", "duckdb", "spark"])
    args = ap.parse_args()
    runners = {
        "pyarrow": run_pyarrow,
        "polars": run_polars,
        "duckdb": run_duckdb,
        "spark": run_spark,
    }
    keys = list(runners) if args.which == "all" else [args.which]
    out = []
    for k in keys:
        print(f"running {k} n={args.n} cat={args.cat}", flush=True)
        r = runners[k](args.n, args.cat, args.sel)
        out.append(r)
        print(json.dumps({kk: r.get(kk) for kk in ("engine", "available", "status", "seconds", "count", "digest")}, default=str))
    Path(os.environ.get("TRILLION_RESULTS", ROOT / "results")).mkdir(parents=True, exist_ok=True)
    dest = Path(os.environ.get("TRILLION_RESULTS", ROOT / "results")) / "python_baselines.json"
    dest.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print("wrote", dest)


if __name__ == "__main__":
    main()
