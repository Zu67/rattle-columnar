#!/usr/bin/env python3
"""DuckDB / Polars / PyArrow baselines on the host box, multithreaded.

Each engine processes contiguous logical chunks. Chunks are independent, so the
host runs `--threads` concurrent chunk streams (Python threads; the engines
release the GIL in native code). Engine-internal threads are set to 1 so the
total parallelism is `--threads`, matching the native/Rattle thread counts.

Predicate + projection run inside the engine:
  DuckDB : SQL over an Arrow chunk (decimal(38) exact wrap64 arithmetic)
  Polars : lazy expressions (wrapping mul/add on UInt64)
  PyArrow: pyarrow.compute kernels (wrapping uint64 arithmetic)
Generation (vectorized numpy SplitMix64) and the exact digest/aggregate reduction
(numpy) are shared Python code and are included in end-to-end time.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "host"))
from vec_common import VAcc, columns, digest_rows, xor_reduce  # noqa: E402
import numpy as np  # noqa: E402

CHUNK = 1_000_000


def ranges(n, t):
    base, rem = divmod(n, t)
    out, s = [], 0
    for i in range(t):
        e = s + base + (1 if i < rem else 0)
        out.append((s, e))
        s = e
    return out


class Duck:
    name = "duckdb"

    def __init__(self, cat, sel):
        import duckdb
        self.con = duckdb.connect()
        self.con.execute("SET threads=1")
        self.cat, self.sel = cat, sel
        M = "18446744073709551616::DECIMAL(38,0)"
        H = "9223372036854775808::DECIMAL(38,0)"
        au = "CASE WHEN a < 0 THEN a::DECIMAL(38,0) + {M} ELSE a::DECIMAL(38,0) END".format(M=M)
        bu = "CASE WHEN b < 0 THEN b::DECIMAL(38,0) + {M} ELSE b::DECIMAL(38,0) END".format(M=M)
        pab = f"(CASE WHEN (({au}) * 3 + ({bu})) % {M} >= {H} THEN (({au}) * 3 + ({bu})) % {M} - {M} ELSE (({au}) * 3 + ({bu})) % {M} END)::BIGINT"
        if cat != "C":
            self.q = f"SELECT idx, {pab} AS proj FROM t WHERE a > 100 AND c < 500 AND valid"
        else:
            diff = f"(({au}) - c32::DECIMAL(38,0))"
            pn = f"(CASE WHEN {diff} < 0 THEN {diff} + {M} ELSE {diff} END)"
            pneg = f"(CASE WHEN {pn} >= {H} THEN {pn} - {M} ELSE {pn} END)::BIGINT"
            self.q = (f"SELECT idx, CASE WHEN a > 0 THEN {pab} ELSE {pneg} END AS proj FROM t "
                      f"WHERE (({au}) % 10000) < {sel} AND valid")
        self.version = duckdb.__version__

    def query(self, pdf):
        self.con.register("t", pdf)
        out = self.con.execute(self.q).fetchnumpy()
        self.con.unregister("t")
        return out["idx"].view(np.uint64), out["proj"].astype(np.int64)


class Polars:
    name = "polars"

    def __init__(self, cat, sel):
        import polars as pl
        self.pl = pl
        self.cat, self.sel = cat, sel
        self.version = pl.__version__

    def query(self, pdf):
        pl = self.pl
        lf = pl.DataFrame(pdf).lazy()
        au = pl.col("au")
        bu = pl.col("bu")
        pab = (au * 3 + bu).cast(pl.Int64, wrap_numerical=True)
        if self.cat != "C":
            lf = lf.filter((pl.col("a") > 100) & (pl.col("c") < 500) & pl.col("valid")).select("idx", pab.alias("proj"))
        else:
            pneg = (pl.col("a") - pl.col("c32").cast(pl.Int64)).cast(pl.UInt64, wrap_numerical=True).cast(pl.Int64, wrap_numerical=True)
            lf = lf.filter(((au % 10000) < self.sel) & pl.col("valid")).select(
                "idx", pl.when(pl.col("a") > 0).then(pab).otherwise(pneg).alias("proj"))
        df = lf.collect()
        return df["idx"].to_numpy().view(np.uint64), df["proj"].to_numpy().astype(np.int64)


class Arrow:
    name = "pyarrow"

    def __init__(self, cat, sel):
        import pyarrow as pa
        import pyarrow.compute as pc
        self.pa, self.pc = pa, pc
        self.cat, self.sel = cat, sel
        self.version = pa.__version__

    def query(self, pdf):
        pa, pc = self.pa, self.pc
        t = pa.table(pdf)
        a, b = t["a"], t["b"]
        au = t["au"]
        bu = t["bu"]
        pab = pc.add(pc.multiply(au, pa.scalar(3, pa.uint64())), bu).cast(pa.int64(), safe=False)
        if self.cat != "C":
            mask = pc.and_(pc.and_(pc.greater(a, 100), pc.less(t["c"], 500)), t["valid"])
            proj = pab
        else:
            mod = pc.subtract(au, pc.multiply(pc.divide(au, pa.scalar(10000, pa.uint64())), pa.scalar(10000, pa.uint64())))
            mask = pc.and_(pc.less(mod, pa.scalar(self.sel, pa.uint64())), t["valid"])
            pneg = pc.subtract_checked(a, t["c32"].cast(pa.int64())) if False else pc.subtract(a.cast(pa.uint64(), safe=False), t["c32"].cast(pa.int64()).cast(pa.uint64(), safe=False)).cast(pa.int64(), safe=False)
            proj = pc.if_else(pc.greater(a, 0), pab, pneg)
        idx = pc.filter(t["idx"], mask).to_numpy(zero_copy_only=False).view(np.uint64)
        pj = pc.filter(proj, mask).to_numpy(zero_copy_only=False).astype(np.int64)
        return idx, pj


ENGINES = {"duckdb": Duck, "polars": Polars, "pyarrow": Arrow}


def run(engine: str, n: int, cat: str, threads: int, sel: int = 1250, tile: int = 65536) -> dict:
    cat = cat.upper()
    try:
        engines = [ENGINES[engine](cat, sel) for _ in range(threads)]
    except ImportError as e:
        return {"engine": engine, "available": False, "error": str(e)}

    def stream(args):
        eng, (s, e) = args
        acc = VAcc()
        pos = s
        while pos < e:
            m = min(CHUNK, e - pos)
            logical = np.arange(pos, pos + m, dtype=np.uint64)
            vrows = logical % np.uint64(tile) if cat == "A" else logical
            a, b, c, c32, valid = columns(vrows)
            pdf = {"idx": logical.view(np.int64), "a": a, "b": b, "c": c, "c32": c32, "valid": valid,
                   "au": a.view(np.uint64), "bu": b.view(np.uint64),
                   "c32u": (c32 & 0xFFFFFFFF).astype(np.uint64)}
            k_idx, k_proj = eng.query(pdf)
            acc.rows_seen += m
            acc.idx_xor ^= xor_reduce(logical)
            if len(k_idx):
                acc.count += len(k_idx)
                acc.sum += int(k_proj.astype(object).sum())
                mn, mx = int(k_proj.min()), int(k_proj.max())
                acc.min_v = mn if acc.min_v is None else min(acc.min_v, mn)
                acc.max_v = mx if acc.max_v is None else max(acc.max_v, mx)
                acc.digest ^= xor_reduce(digest_rows(k_idx, k_proj))
            pos += m
        return (s, e, acc)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        parts = list(ex.map(stream, zip(engines, ranges(n, threads))))
    dt = time.perf_counter() - t0
    acc = VAcc()
    prev, ok = 0, True
    for s, e, a_ in sorted(parts, key=lambda x: x[0]):
        ok = ok and s == prev
        prev = e
        acc.merge_tuple(a_.as_tuple())
    d = acc.as_dict()
    nu = tile if cat == "A" else n
    d.update({"engine": engine, "available": True, "version": engines[0].version, "category": cat,
              "n_logical": n, "n_unique": nu, "threads": threads, "seconds": dt,
              "logical_rows_per_sec": n / dt if dt else 0, "partition_coverage_ok": ok and prev == n,
              "sel_threshold": sel})
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=list(ENGINES))
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--cat", default="B")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--sel", type=int, default=1250)
    a = ap.parse_args()
    print(json.dumps(run(a.engine, a.n, a.cat, a.threads, a.sel), indent=2, default=str))


if __name__ == "__main__":
    main()
