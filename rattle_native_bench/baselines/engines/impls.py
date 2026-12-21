"""Expert-quality engine kernels using each library's native columnar ops.

All arithmetic is wrapping uint64 so results match the locked i64 oracle.
Row order is preserved (DuckDB uses an explicit idx + ORDER BY).
"""

from __future__ import annotations

import struct
import zlib
from typing import Callable

import numpy as np

from rattle_native_bench.datasets.format import Dataset, encode_result, page_bytes
from rattle_native_bench.datasets.generators import unpack_u10
from rattle_native_bench.workloads.oracle import _horner_y, _proj_3a_b


class SkipEngine(Exception):
    """Engine cannot run this workload with a native (non-NumPy) implementation."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _engine_versions() -> dict:
    out = {}
    for name in ("numpy", "pyarrow", "duckdb", "polars"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception as e:  # noqa: BLE001
            out[name] = f"MISSING ({type(e).__name__})"
    return out


def available_engines() -> list[str]:
    names = []
    vers = _engine_versions()
    for n in ("numpy", "pyarrow", "duckdb", "polars"):
        if not str(vers[n]).startswith("MISSING"):
            names.append(n)
    return names


def _w1_numpy(ds: Dataset) -> bytes:
    y = _horner_y(ds.a, ds.b)
    return encode_result("W1_numerical", ds.n, y.astype("<i8").tobytes())


def _w2_numpy(ds: Dataset) -> bytes:
    keep = ds.validity_bool() & (ds.a > ds.header.lo) & (ds.a < ds.header.hi)
    compact = np.ascontiguousarray(ds.a[keep], dtype="<i8")
    return encode_result("W2_filter", int(compact.size), compact.tobytes())


def _w3_numpy(ds: Dataset) -> bytes:
    keep = ds.validity_bool() & (ds.a > ds.header.thresh)
    y = np.zeros(ds.n, dtype=np.int64)
    if np.any(keep):
        y[keep] = _proj_3a_b(ds.a[keep], ds.b[keep])
    return encode_result("W3_cond_arith", ds.n, y.astype("<i8").tobytes())


def _w4_numpy(ds: Dataset) -> bytes:
    keep = ds.validity_bool() & (ds.a > ds.header.thresh)
    sel = ds.a[keep]
    count = int(sel.size)
    if count == 0:
        payload = struct.pack("<qqqq", 0, np.iinfo(np.int64).max, np.iinfo(np.int64).min, 0)
    else:
        total = sel.astype(np.uint64).sum(dtype=np.uint64).view(np.int64)
        payload = struct.pack("<qqqq", int(total), int(sel.min()), int(sel.max()), count)
    return encode_result("W4_reduction", 4, payload)


def _w5_numpy(ds: Dataset) -> bytes:
    n = ds.n
    pop = int(np.unpackbits(ds.valid, bitorder="little")[:n].sum())
    unpacked = unpack_u10(ds.packed, n)
    compact = np.ascontiguousarray(unpacked[ds.validity_bool()], dtype="<u4")
    return encode_result("W5_bitmanip", int(compact.size), compact.tobytes(), extra_u64=pop)


def _w6_numpy(ds: Dataset) -> bytes:
    # Fused: decompress one L2 tile, immediately filter+project, reuse scratch.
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
        assert len(page) == pb
        pa = np.frombuffer(page, dtype="<i8", count=page_rows, offset=0)
        pbcol = np.frombuffer(page, dtype="<i8", count=page_rows, offset=page_rows * 8)
        pv = np.frombuffer(page, dtype=np.uint8, count=v_page, offset=page_rows * 24)
        pvalid = np.unpackbits(pv, bitorder="little")[:page_rows].astype(bool)
        keep = pvalid & (pa > ds.header.thresh)
        if np.any(keep):
            parts.append(_proj_3a_b(pa[keep], pbcol[keep]))
    compact = np.concatenate(parts).astype("<i8") if parts else np.zeros(0, dtype="<i8")
    return encode_result("W6_compressed", int(compact.size), compact.tobytes())


def _pyarrow():
    import pyarrow as pa
    import pyarrow.compute as pc

    return pa, pc


def _w1_pyarrow(ds: Dataset) -> bytes:
    pa, pc = _pyarrow()
    a = pa.array(ds.a.view(np.uint64), type=pa.uint64())
    b = pa.array(ds.b.view(np.uint64), type=pa.uint64())
    # Horner: ((a*3 + 5)*a + 7)*a + b  wrapping u64
    t = pc.add(pc.multiply(a, pa.scalar(3, type=pa.uint64())), pa.scalar(5, type=pa.uint64()))
    t = pc.add(pc.multiply(t, a), pa.scalar(7, type=pa.uint64()))
    t = pc.add(pc.multiply(t, a), b)
    y = np.asarray(t).view(np.int64)
    return encode_result("W1_numerical", ds.n, np.ascontiguousarray(y, dtype="<i8").tobytes())


def _w2_pyarrow(ds: Dataset) -> bytes:
    pa, pc = _pyarrow()
    a = pa.array(ds.a)
    keep = pa.array(ds.validity_bool())
    keep = pc.and_(keep, pc.greater(a, pa.scalar(ds.header.lo)))
    keep = pc.and_(keep, pc.less(a, pa.scalar(ds.header.hi)))
    compact = np.ascontiguousarray(np.asarray(pc.filter(a, keep)), dtype="<i8")
    return encode_result("W2_filter", int(compact.size), compact.tobytes())


def _w3_pyarrow(ds: Dataset) -> bytes:
    pa, pc = _pyarrow()
    a_u = pa.array(ds.a.view(np.uint64), type=pa.uint64())
    b_u = pa.array(ds.b.view(np.uint64), type=pa.uint64())
    keep = pc.and_(pa.array(ds.validity_bool()), pc.greater(pa.array(ds.a), pa.scalar(ds.header.thresh)))
    proj = pc.add(pc.multiply(a_u, pa.scalar(3, type=pa.uint64())), b_u)
    zero = pa.scalar(0, type=pa.uint64())
    y = np.asarray(pc.if_else(keep, proj, zero)).view(np.int64)
    return encode_result("W3_cond_arith", ds.n, np.ascontiguousarray(y, dtype="<i8").tobytes())


def _w4_pyarrow(ds: Dataset) -> bytes:
    pa, pc = _pyarrow()
    a = pa.array(ds.a)
    keep = pc.and_(pa.array(ds.validity_bool()), pc.greater(a, pa.scalar(ds.header.thresh)))
    sel = np.asarray(pc.filter(a, keep), dtype=np.int64)
    count = int(sel.size)
    if count == 0:
        payload = struct.pack("<qqqq", 0, np.iinfo(np.int64).max, np.iinfo(np.int64).min, 0)
    else:
        total = sel.astype(np.uint64).sum(dtype=np.uint64).view(np.int64)
        payload = struct.pack("<qqqq", int(total), int(sel.min()), int(sel.max()), count)
    return encode_result("W4_reduction", 4, payload)


def _w5_pyarrow(ds: Dataset) -> bytes:
    raise SkipEngine("no_native_10bit_unpack")


def _w6_pyarrow(ds: Dataset) -> bytes:
    pa, pc = _pyarrow()
    page_rows = ds.header.page_rows
    pb = page_bytes(page_rows)
    v_page = page_rows // 8
    pos = 0
    parts = []
    stream = ds.zlib
    thresh = pa.scalar(ds.header.thresh)
    three = pa.scalar(3, type=pa.uint64())
    for _ in range(ds.header.n_pages):
        clen = struct.unpack_from("<I", stream, pos)[0]
        pos += 4
        page = zlib.decompress(stream[pos : pos + clen])
        pos += clen
        assert len(page) == pb
        pa_a = pa.array(np.frombuffer(page, dtype="<i8", count=page_rows, offset=0))
        pa_b = pa.array(np.frombuffer(page, dtype="<i8", count=page_rows, offset=page_rows * 8))
        pv = np.frombuffer(page, dtype=np.uint8, count=v_page, offset=page_rows * 24)
        pvalid = pa.array(np.unpackbits(pv, bitorder="little")[:page_rows].astype(bool))
        keep = pc.and_(pvalid, pc.greater(pa_a, thresh))
        if pc.sum(keep.cast(pa.int64())).as_py():
            fa = np.asarray(pc.filter(pa_a, keep)).view(np.uint64)
            fb = np.asarray(pc.filter(pa_b, keep)).view(np.uint64)
            parts.append((fa * np.uint64(3) + fb).view(np.int64))
    compact = np.concatenate(parts).astype("<i8") if parts else np.zeros(0, dtype="<i8")
    return encode_result("W6_compressed", int(compact.size), compact.tobytes())


def _duckdb():
    import duckdb

    return duckdb


def _w1_duckdb(ds: Dataset) -> bytes:
    duckdb = _duckdb()
    con = duckdb.connect()
    _register_cols(con, ds)
    # DuckDB traps UINT64 overflow. Wrap after each Horner step in 128-bit.
    mask = "18446744073709551615::UHUGEINT"
    y = con.execute(
        f"SELECT ((((((a_u::UHUGEINT * 3 + 5) & {mask}) * a_u::UHUGEINT + 7) & {mask})"
        f" * a_u::UHUGEINT + b_u::UHUGEINT) & {mask})::UBIGINT AS y "
        "FROM t ORDER BY idx"
    ).fetchnumpy()["y"]
    y = np.asarray(y, dtype=np.uint64).view(np.int64)
    con.close()
    return encode_result("W1_numerical", ds.n, np.ascontiguousarray(y, dtype="<i8").tobytes())


def _u64_view(x: np.ndarray) -> np.ndarray:
    """Bit-pattern uint64 of an int64 column (wrapping two's complement)."""
    return np.ascontiguousarray(x).view(np.uint64)


def _register_cols(con, ds: Dataset):
    n = ds.n
    con.execute("PRAGMA threads=1")
    a_u = _u64_view(ds.a)
    b_u = _u64_view(ds.b)
    # Arrow registration is the expert path (zero-copy from numpy via pyarrow).
    try:
        import pyarrow as pa

        table = pa.table({
            "idx": np.arange(n, dtype=np.int64),
            "a": ds.a,
            "b": ds.b,
            "a_u": a_u,
            "b_u": b_u,
            "valid": ds.validity_bool(),
        })
        con.register("t", table)
        return
    except Exception:  # noqa: BLE001
        pass
    con.execute(
        "CREATE TABLE t AS SELECT * FROM (SELECT UNNEST(?::BIGINT[]) idx, UNNEST(?::BIGINT[]) a, "
        "UNNEST(?::BIGINT[]) b, UNNEST(?::UBIGINT[]) a_u, UNNEST(?::UBIGINT[]) b_u, "
        "UNNEST(?::BOOLEAN[]) valid)",
        [list(range(n)), ds.a.tolist(), ds.b.tolist(), a_u.tolist(), b_u.tolist(),
         ds.validity_bool().tolist()],
    )


def _w2_duckdb(ds: Dataset) -> bytes:
    duckdb = _duckdb()
    con = duckdb.connect()
    _register_cols(con, ds)
    y = con.execute(
        "SELECT a FROM t WHERE valid AND a > ? AND a < ? ORDER BY idx",
        [ds.header.lo, ds.header.hi],
    ).fetchnumpy()["a"]
    compact = np.ascontiguousarray(np.asarray(y, dtype="<i8"))
    con.close()
    return encode_result("W2_filter", int(compact.size), compact.tobytes())


def _w3_duckdb(ds: Dataset) -> bytes:
    duckdb = _duckdb()
    con = duckdb.connect()
    _register_cols(con, ds)
    y = con.execute(
        "SELECT CASE WHEN valid AND a > ? THEN "
        "((a_u::UHUGEINT * 3 + b_u::UHUGEINT) & 18446744073709551615::UHUGEINT)::UBIGINT "
        "ELSE 0::UBIGINT END AS y FROM t ORDER BY idx",
        [ds.header.thresh],
    ).fetchnumpy()["y"]
    y = np.asarray(y, dtype=np.uint64).view(np.int64)
    con.close()
    return encode_result("W3_cond_arith", ds.n, np.ascontiguousarray(y, dtype="<i8").tobytes())


def _w4_duckdb(ds: Dataset) -> bytes:
    duckdb = _duckdb()
    con = duckdb.connect()
    _register_cols(con, ds)
    row = con.execute(
        "SELECT COALESCE(SUM(a_u::UHUGEINT), 0), MIN(a), MAX(a), COUNT(*) "
        "FROM t WHERE valid AND a > ?",
        [ds.header.thresh],
    ).fetchone()
    con.close()
    total, mn, mx, count = row
    if count == 0:
        mn = int(np.iinfo(np.int64).max)
        mx = int(np.iinfo(np.int64).min)
        total = 0
    total_i = int(total) & ((1 << 64) - 1)
    if total_i >= 1 << 63:
        total_i -= 1 << 64
    payload = struct.pack("<qqqq", total_i, int(mn), int(mx), int(count))
    return encode_result("W4_reduction", 4, payload)


def _w5_duckdb(ds: Dataset) -> bytes:
    raise SkipEngine("no_native_10bit_unpack")


def _w6_duckdb(ds: Dataset) -> bytes:
    # Decompress tiles then DuckDB filter+project per tile (fused at the page grain).
    duckdb = _duckdb()
    con = duckdb.connect()
    con.execute("PRAGMA threads=1")
    page_rows = ds.header.page_rows
    pb = page_bytes(page_rows)
    v_page = page_rows // 8
    pos = 0
    parts = []
    stream = ds.zlib
    try:
        import pyarrow as pa
    except Exception:  # noqa: BLE001
        pa = None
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
                "a": a,
                "b": b,
                "a_u": _u64_view(a),
                "b_u": _u64_view(b),
                "valid": valid,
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
            "SELECT ((a_u::UHUGEINT * 3 + b_u::UHUGEINT) & 18446744073709551615::UHUGEINT)::UBIGINT AS y "
            "FROM p WHERE valid AND a > ? ORDER BY idx",
            [ds.header.thresh],
        ).fetchnumpy()
        col = y.get("y")
        if col is not None and len(col):
            parts.append(np.asarray(col, dtype=np.uint64).view(np.int64))
        if pa is not None:
            con.unregister("p")
    compact = np.concatenate(parts).astype("<i8") if parts else np.zeros(0, dtype="<i8")
    con.close()
    return encode_result("W6_compressed", int(compact.size), compact.tobytes())


def _polars():
    import polars as pl

    return pl


def _pl_frame(ds: Dataset):
    pl = _polars()
    return pl.DataFrame({
        "idx": np.arange(ds.n, dtype=np.int64),
        "a": ds.a,
        "b": ds.b,
        "a_u": _u64_view(ds.a),
        "b_u": _u64_view(ds.b),
        "valid": ds.validity_bool(),
    })


def _w1_polars(ds: Dataset) -> bytes:
    pl = _polars()
    df = pl.DataFrame({
        "a": ds.a.view(np.uint64),
        "b": ds.b.view(np.uint64),
    }).with_columns(pl.col("a").cast(pl.UInt64), pl.col("b").cast(pl.UInt64))
    y = df.select((((pl.col("a") * 3 + 5) * pl.col("a") + 7) * pl.col("a") + pl.col("b")).alias("y"))["y"]
    arr = y.to_numpy().astype(np.uint64, copy=False).view(np.int64)
    return encode_result("W1_numerical", ds.n, np.ascontiguousarray(arr, dtype="<i8").tobytes())


def _w2_polars(ds: Dataset) -> bytes:
    df = _pl_frame(ds)
    compact = (
        df.filter(pl_col_valid_range(ds))
        .sort("idx")["a"]
        .to_numpy()
    )
    compact = np.ascontiguousarray(compact, dtype="<i8")
    return encode_result("W2_filter", int(compact.size), compact.tobytes())


def pl_col_valid_range(ds: Dataset):
    pl = _polars()
    return (pl.col("valid")) & (pl.col("a") > ds.header.lo) & (pl.col("a") < ds.header.hi)


def _w3_polars(ds: Dataset) -> bytes:
    pl = _polars()
    df = _pl_frame(ds)
    y = df.select(
        pl.when(pl.col("valid") & (pl.col("a") > ds.header.thresh))
        .then((pl.col("a_u") * 3 + pl.col("b_u")))
        .otherwise(pl.lit(0, dtype=pl.UInt64))
        .alias("y")
    )["y"].to_numpy().astype(np.uint64, copy=False).view(np.int64)
    return encode_result("W3_cond_arith", ds.n, np.ascontiguousarray(y, dtype="<i8").tobytes())


def _w4_polars(ds: Dataset) -> bytes:
    pl = _polars()
    df = _pl_frame(ds).filter(pl.col("valid") & (pl.col("a") > ds.header.thresh))
    if df.height == 0:
        payload = struct.pack("<qqqq", 0, np.iinfo(np.int64).max, np.iinfo(np.int64).min, 0)
    else:
        sel = df["a"].to_numpy()
        total = sel.astype(np.uint64).sum(dtype=np.uint64).view(np.int64)
        payload = struct.pack("<qqqq", int(total), int(sel.min()), int(sel.max()), int(sel.size))
    return encode_result("W4_reduction", 4, payload)


def _w5_polars(ds: Dataset) -> bytes:
    raise SkipEngine("no_native_10bit_unpack")


def _w6_polars(ds: Dataset) -> bytes:
    pl = _polars()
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
            "a": a,
            "b": b,
            "a_u": _u64_view(a),
            "b_u": _u64_view(b),
            "valid": valid,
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
    return encode_result("W6_compressed", int(compact.size), compact.tobytes())


KERNELS: dict[str, dict[str, Callable[[Dataset], bytes]]] = {
    "numpy": {
        "W1_numerical": _w1_numpy,
        "W2_filter": _w2_numpy,
        "W3_cond_arith": _w3_numpy,
        "W4_reduction": _w4_numpy,
        "W5_bitmanip": _w5_numpy,
        "W6_compressed": _w6_numpy,
    },
    "pyarrow": {
        "W1_numerical": _w1_pyarrow,
        "W2_filter": _w2_pyarrow,
        "W3_cond_arith": _w3_pyarrow,
        "W4_reduction": _w4_pyarrow,
        # W5 skipped: Arrow has no native 10-bit packed type.
        "W6_compressed": _w6_pyarrow,
    },
    "duckdb": {
        "W1_numerical": _w1_duckdb,
        "W2_filter": _w2_duckdb,
        "W3_cond_arith": _w3_duckdb,
        "W4_reduction": _w4_duckdb,
        # W5 skipped: no native 10-bit unpack.
        "W6_compressed": _w6_duckdb,
    },
    "polars": {
        "W1_numerical": _w1_polars,
        "W2_filter": _w2_polars,
        "W3_cond_arith": _w3_polars,
        "W4_reduction": _w4_polars,
        # W5 skipped: no native 10-bit unpack.
        "W6_compressed": _w6_polars,
    },
}


def run_engine(engine: str, workload: str, ds: Dataset) -> bytes:
    fns = KERNELS.get(engine) or {}
    fn = fns.get(workload)
    if fn is None:
        raise SkipEngine("no_native_10bit_unpack" if workload == "W5_bitmanip" else f"unsupported {workload}")
    return fn(ds)
