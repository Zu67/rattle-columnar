"""Prepare-once engine sessions: kernel-only timed path, encode after the loop."""

from __future__ import annotations

import os
import struct
import zlib

import numpy as np

from rattle_native_bench.baselines.engines.impls import (
    SkipEngine,
    _horner_y,
    _pl_frame,
    _polars,
    _proj_3a_b,
    _pyarrow,
    _register_cols,
    _u64_view,
    _duckdb,
)
from rattle_native_bench.datasets.format import Dataset, encode_result, page_bytes
from rattle_native_bench.datasets.generators import unpack_u10


def pin_engine_threads() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    os.environ.setdefault("ARROW_NUM_THREADS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")


class EngineSession:
    """Constructs engine inputs once; `run_kernel` is the timed region."""

    def __init__(self, engine: str, workload: str, ds: Dataset):
        pin_engine_threads()
        self.engine = engine
        self.workload = workload
        self.ds = ds
        self.con = None
        self.pa = None
        self.pc = None
        self.pl = None
        self.df = None
        self._count = 0
        self._extra = 0
        self._payload = b""
        if workload == "W5_bitmanip" and engine != "numpy":
            raise SkipEngine("no_native_10bit_unpack")
        if engine == "pyarrow":
            self.pa, self.pc = _pyarrow()
            self._prep_pyarrow()
        elif engine == "duckdb":
            self.con = _duckdb().connect()
            self.con.execute("PRAGMA threads=1")
            if workload != "W6_compressed":
                _register_cols(self.con, ds)
            try:
                import pyarrow as pa

                self.pa = pa
            except Exception:  # noqa: BLE001
                self.pa = None
        elif engine == "polars":
            self.pl = _polars()
            if workload == "W1_numerical":
                pl = self.pl
                self.df = pl.DataFrame({
                    "a": ds.a.view(np.uint64),
                    "b": ds.b.view(np.uint64),
                }).with_columns(pl.col("a").cast(pl.UInt64), pl.col("b").cast(pl.UInt64))
            elif workload != "W6_compressed":
                self.df = _pl_frame(ds)
        elif engine == "numpy":
            self._valid = ds.validity_bool()
        else:
            raise SkipEngine(f"unknown engine {engine}")

    def _prep_pyarrow(self):
        pa, _pc = self.pa, self.pc
        ds = self.ds
        self.pa_a = pa.array(ds.a)
        self.pa_b = pa.array(ds.b)
        self.pa_a_u = pa.array(ds.a.view(np.uint64), type=pa.uint64())
        self.pa_b_u = pa.array(ds.b.view(np.uint64), type=pa.uint64())
        self.pa_valid = pa.array(ds.validity_bool())
        self.pa_lo = pa.scalar(ds.header.lo)
        self.pa_hi = pa.scalar(ds.header.hi)
        self.pa_thresh = pa.scalar(ds.header.thresh)
        self.pa_three = pa.scalar(3, type=pa.uint64())
        self.pa_five = pa.scalar(5, type=pa.uint64())
        self.pa_seven = pa.scalar(7, type=pa.uint64())
        self.pa_zero_u = pa.scalar(0, type=pa.uint64())

    def run_kernel(self) -> None:
        """Timed: kernel / query only. No connect, no encode."""
        eng, wl, ds = self.engine, self.workload, self.ds
        if eng == "numpy":
            self._run_numpy()
        elif eng == "pyarrow":
            self._run_pyarrow()
        elif eng == "duckdb":
            self._run_duckdb()
        elif eng == "polars":
            self._run_polars()
        else:
            raise SkipEngine(f"unknown engine {eng}")

    def encode(self) -> bytes:
        return encode_result(self.workload, self._count, self._payload, extra_u64=self._extra)

    def close(self) -> None:
        if self.con is not None:
            self.con.close()
            self.con = None

    def _set_i64(self, arr, count=None, extra=0):
        a = np.ascontiguousarray(arr, dtype="<i8")
        self._payload = a.tobytes()
        self._count = int(a.size if count is None else count)
        self._extra = extra

    def _run_numpy(self):
        ds, wl, valid = self.ds, self.workload, self._valid
        if wl == "W1_numerical":
            self._set_i64(_horner_y(ds.a, ds.b), ds.n)
        elif wl == "W2_filter":
            keep = valid & (ds.a > ds.header.lo) & (ds.a < ds.header.hi)
            self._set_i64(ds.a[keep])
        elif wl == "W3_cond_arith":
            keep = valid & (ds.a > ds.header.thresh)
            y = np.zeros(ds.n, dtype=np.int64)
            if np.any(keep):
                y[keep] = _proj_3a_b(ds.a[keep], ds.b[keep])
            self._set_i64(y, ds.n)
        elif wl == "W4_reduction":
            keep = valid & (ds.a > ds.header.thresh)
            sel = ds.a[keep]
            count = int(sel.size)
            if count == 0:
                payload = struct.pack("<qqqq", 0, np.iinfo(np.int64).max, np.iinfo(np.int64).min, 0)
            else:
                total = sel.astype(np.uint64).sum(dtype=np.uint64).view(np.int64)
                payload = struct.pack("<qqqq", int(total), int(sel.min()), int(sel.max()), count)
            self._payload = payload
            self._count = 4
            self._extra = 0
        elif wl == "W5_bitmanip":
            n = ds.n
            pop = int(np.unpackbits(ds.valid, bitorder="little")[:n].sum())
            unpacked = unpack_u10(ds.packed, n)
            compact = np.ascontiguousarray(unpacked[valid], dtype="<u4")
            self._payload = compact.tobytes()
            self._count = int(compact.size)
            self._extra = pop
        elif wl == "W6_compressed":
            self._run_w6_numpy()
        else:
            raise SkipEngine(f"unsupported {wl}")

    def _run_w6_numpy(self):
        ds = self.ds
        page_rows = ds.header.page_rows
        pb = page_bytes(page_rows)
        v_page = page_rows // 8
        pos = 0
        parts = []
        stream = ds.zlib
        for _ in range(ds.header.n_pages):
            clen = struct.unpack_from("<I", stream, pos)[0]
            pos += 4
            page = zlib.decompress(stream[pos : pos + clen])
            pos += clen
            pa = np.frombuffer(page, dtype="<i8", count=page_rows, offset=0)
            pbcol = np.frombuffer(page, dtype="<i8", count=page_rows, offset=page_rows * 8)
            pv = np.frombuffer(page, dtype=np.uint8, count=v_page, offset=page_rows * 24)
            pvalid = np.unpackbits(pv, bitorder="little")[:page_rows].astype(bool)
            keep = pvalid & (pa > ds.header.thresh)
            if np.any(keep):
                parts.append(_proj_3a_b(pa[keep], pbcol[keep]))
        compact = np.concatenate(parts).astype("<i8") if parts else np.zeros(0, dtype="<i8")
        self._set_i64(compact)

    def _run_pyarrow(self):
        pa, pc, ds, wl = self.pa, self.pc, self.ds, self.workload
        if wl == "W1_numerical":
            t = pc.add(pc.multiply(self.pa_a_u, self.pa_three), self.pa_five)
            t = pc.add(pc.multiply(t, self.pa_a_u), self.pa_seven)
            t = pc.add(pc.multiply(t, self.pa_a_u), self.pa_b_u)
            self._set_i64(np.asarray(t).view(np.int64), ds.n)
        elif wl == "W2_filter":
            keep = pc.and_(self.pa_valid, pc.greater(self.pa_a, self.pa_lo))
            keep = pc.and_(keep, pc.less(self.pa_a, self.pa_hi))
            self._set_i64(np.asarray(pc.filter(self.pa_a, keep)))
        elif wl == "W3_cond_arith":
            keep = pc.and_(self.pa_valid, pc.greater(self.pa_a, self.pa_thresh))
            proj = pc.add(pc.multiply(self.pa_a_u, self.pa_three), self.pa_b_u)
            y = np.asarray(pc.if_else(keep, proj, self.pa_zero_u)).view(np.int64)
            self._set_i64(y, ds.n)
        elif wl == "W4_reduction":
            keep = pc.and_(self.pa_valid, pc.greater(self.pa_a, self.pa_thresh))
            sel = np.asarray(pc.filter(self.pa_a, keep), dtype=np.int64)
            count = int(sel.size)
            if count == 0:
                payload = struct.pack("<qqqq", 0, np.iinfo(np.int64).max, np.iinfo(np.int64).min, 0)
            else:
                total = sel.astype(np.uint64).sum(dtype=np.uint64).view(np.int64)
                payload = struct.pack("<qqqq", int(total), int(sel.min()), int(sel.max()), count)
            self._payload = payload
            self._count = 4
            self._extra = 0
        elif wl == "W6_compressed":
            page_rows = ds.header.page_rows
            pb = page_bytes(page_rows)
            v_page = page_rows // 8
            pos = 0
            parts = []
            stream = ds.zlib
            for _ in range(ds.header.n_pages):
                clen = struct.unpack_from("<I", stream, pos)[0]
                pos += 4
                page = zlib.decompress(stream[pos : pos + clen])
                pos += clen
                pa_a = pa.array(np.frombuffer(page, dtype="<i8", count=page_rows, offset=0))
                pa_b = pa.array(np.frombuffer(page, dtype="<i8", count=page_rows, offset=page_rows * 8))
                pv = np.frombuffer(page, dtype=np.uint8, count=v_page, offset=page_rows * 24)
                pvalid = pa.array(np.unpackbits(pv, bitorder="little")[:page_rows].astype(bool))
                keep = pc.and_(pvalid, pc.greater(pa_a, self.pa_thresh))
                if pc.sum(keep.cast(pa.int64())).as_py():
                    fa = np.asarray(pc.filter(pa_a, keep)).view(np.uint64)
                    fb = np.asarray(pc.filter(pa_b, keep)).view(np.uint64)
                    parts.append((fa * np.uint64(3) + fb).view(np.int64))
            compact = np.concatenate(parts).astype("<i8") if parts else np.zeros(0, dtype="<i8")
            self._set_i64(compact)
        else:
            raise SkipEngine(f"unsupported {wl}")

    def _run_duckdb(self):
        ds, wl, con = self.ds, self.workload, self.con
        mask = "18446744073709551615::UHUGEINT"
        if wl == "W1_numerical":
            y = con.execute(
                f"SELECT ((((((a_u::UHUGEINT * 3 + 5) & {mask}) * a_u::UHUGEINT + 7) & {mask})"
                f" * a_u::UHUGEINT + b_u::UHUGEINT) & {mask})::UBIGINT AS y FROM t ORDER BY idx"
            ).fetchnumpy()["y"]
            self._set_i64(np.asarray(y, dtype=np.uint64).view(np.int64), ds.n)
        elif wl == "W2_filter":
            y = con.execute(
                "SELECT a FROM t WHERE valid AND a > ? AND a < ? ORDER BY idx",
                [ds.header.lo, ds.header.hi],
            ).fetchnumpy()["a"]
            self._set_i64(np.asarray(y, dtype="<i8"))
        elif wl == "W3_cond_arith":
            y = con.execute(
                "SELECT CASE WHEN valid AND a > ? THEN "
                f"((a_u::UHUGEINT * 3 + b_u::UHUGEINT) & {mask})::UBIGINT "
                "ELSE 0::UBIGINT END AS y FROM t ORDER BY idx",
                [ds.header.thresh],
            ).fetchnumpy()["y"]
            self._set_i64(np.asarray(y, dtype=np.uint64).view(np.int64), ds.n)
        elif wl == "W4_reduction":
            row = con.execute(
                "SELECT COALESCE(SUM(a_u::UHUGEINT), 0), MIN(a), MAX(a), COUNT(*) "
                "FROM t WHERE valid AND a > ?",
                [ds.header.thresh],
            ).fetchone()
            total, mn, mx, count = row
            if count == 0:
                mn = int(np.iinfo(np.int64).max)
                mx = int(np.iinfo(np.int64).min)
                total = 0
            total_i = int(total) & ((1 << 64) - 1)
            if total_i >= 1 << 63:
                total_i -= 1 << 64
            self._payload = struct.pack("<qqqq", total_i, int(mn), int(mx), int(count))
            self._count = 4
            self._extra = 0
        elif wl == "W6_compressed":
            self._run_w6_duckdb()
        else:
            raise SkipEngine(f"unsupported {wl}")

    def _run_w6_duckdb(self):
        ds, con, pa = self.ds, self.con, self.pa
        page_rows = ds.header.page_rows
        pb = page_bytes(page_rows)
        v_page = page_rows // 8
        pos = 0
        parts = []
        stream = ds.zlib
        mask = "18446744073709551615::UHUGEINT"
        for _ in range(ds.header.n_pages):
            clen = struct.unpack_from("<I", stream, pos)[0]
            pos += 4
            page = zlib.decompress(stream[pos : pos + clen])
            pos += clen
            a = np.frombuffer(page, dtype="<i8", count=page_rows, offset=0)
            b = np.frombuffer(page, dtype="<i8", count=page_rows, offset=page_rows * 8)
            pv = np.frombuffer(page, dtype=np.uint8, count=v_page, offset=page_rows * 24)
            valid = np.unpackbits(pv, bitorder="little")[:page_rows].astype(bool)
            if pa is not None:
                con.register("p", pa.table({
                    "idx": np.arange(page_rows, dtype=np.int64),
                    "a": a, "b": b,
                    "a_u": _u64_view(a), "b_u": _u64_view(b), "valid": valid,
                }))
            else:
                con.execute("DROP TABLE IF EXISTS p")
                con.execute(
                    "CREATE TABLE p AS SELECT UNNEST(?::BIGINT[]) idx, UNNEST(?::BIGINT[]) a, "
                    "UNNEST(?::BIGINT[]) b, UNNEST(?::UBIGINT[]) a_u, UNNEST(?::UBIGINT[]) b_u, "
                    "UNNEST(?::BOOLEAN[]) valid",
                    [list(range(page_rows)), a.tolist(), b.tolist(),
                     _u64_view(a).tolist(), _u64_view(b).tolist(), valid.tolist()],
                )
            y = con.execute(
                f"SELECT ((a_u::UHUGEINT * 3 + b_u::UHUGEINT) & {mask})::UBIGINT AS y "
                "FROM p WHERE valid AND a > ? ORDER BY idx",
                [ds.header.thresh],
            ).fetchnumpy()
            col = y.get("y")
            if col is not None and len(col):
                parts.append(np.asarray(col, dtype=np.uint64).view(np.int64))
            if pa is not None:
                con.unregister("p")
        compact = np.concatenate(parts).astype("<i8") if parts else np.zeros(0, dtype="<i8")
        self._set_i64(compact)

    def _run_polars(self):
        pl, ds, wl = self.pl, self.ds, self.workload
        if wl == "W1_numerical":
            y = self.df.select(
                ((((pl.col("a") * 3 + 5) * pl.col("a") + 7) * pl.col("a") + pl.col("b")).alias("y"))
            )["y"]
            self._set_i64(y.to_numpy().astype(np.uint64, copy=False).view(np.int64), ds.n)
        elif wl == "W2_filter":
            compact = self.df.filter(
                (pl.col("valid")) & (pl.col("a") > ds.header.lo) & (pl.col("a") < ds.header.hi)
            ).sort("idx")["a"].to_numpy()
            self._set_i64(compact)
        elif wl == "W3_cond_arith":
            y = self.df.select(
                pl.when(pl.col("valid") & (pl.col("a") > ds.header.thresh))
                .then((pl.col("a_u") * 3 + pl.col("b_u")))
                .otherwise(pl.lit(0, dtype=pl.UInt64))
                .alias("y")
            )["y"].to_numpy().astype(np.uint64, copy=False).view(np.int64)
            self._set_i64(y, ds.n)
        elif wl == "W4_reduction":
            df = self.df.filter(pl.col("valid") & (pl.col("a") > ds.header.thresh))
            if df.height == 0:
                payload = struct.pack("<qqqq", 0, np.iinfo(np.int64).max, np.iinfo(np.int64).min, 0)
            else:
                sel = df["a"].to_numpy()
                total = sel.astype(np.uint64).sum(dtype=np.uint64).view(np.int64)
                payload = struct.pack("<qqqq", int(total), int(sel.min()), int(sel.max()), int(sel.size))
            self._payload = payload
            self._count = 4
            self._extra = 0
        elif wl == "W6_compressed":
            page_rows = ds.header.page_rows
            pb = page_bytes(page_rows)
            v_page = page_rows // 8
            pos = 0
            parts = []
            stream = ds.zlib
            for _ in range(ds.header.n_pages):
                clen = struct.unpack_from("<I", stream, pos)[0]
                pos += 4
                page = zlib.decompress(stream[pos : pos + clen])
                pos += clen
                a = np.frombuffer(page, dtype="<i8", count=page_rows, offset=0)
                b = np.frombuffer(page, dtype="<i8", count=page_rows, offset=page_rows * 8)
                pv = np.frombuffer(page, dtype=np.uint8, count=v_page, offset=page_rows * 24)
                valid = np.unpackbits(pv, bitorder="little")[:page_rows].astype(bool)
                df = pl.DataFrame({
                    "idx": np.arange(page_rows, dtype=np.int64),
                    "a": a, "b": b, "a_u": _u64_view(a), "b_u": _u64_view(b), "valid": valid,
                })
                y = (
                    df.filter(pl.col("valid") & (pl.col("a") > ds.header.thresh))
                    .sort("idx")
                    .select((pl.col("a_u") * 3 + pl.col("b_u")).alias("y"))["y"]
                    .to_numpy()
                )
                if y.size:
                    parts.append(np.asarray(y, dtype=np.uint64).view(np.int64))
            compact = np.concatenate(parts).astype("<i8") if parts else np.zeros(0, dtype="<i8")
            self._set_i64(compact)
        else:
            raise SkipEngine(f"unsupported {wl}")
