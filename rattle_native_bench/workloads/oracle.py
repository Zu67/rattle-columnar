"""Locked reference oracle for all six Track-1 workloads.

Every baseline must match this bit-for-bit. Arithmetic is wrapping two's
complement 64-bit (uint64 operations viewed as int64). NULL semantics use
the Arrow LSB-first validity bitmap: bit=0 is NULL and never participates
in filters, CASE WHEN, or reductions.

ORACLE_VERSION is mixed into the result JSON so a semantics change is
visible in reports.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

from rattle_native_bench.datasets.format import Dataset, encode_result, page_bytes
from rattle_native_bench.datasets.generators import unpack_u10

ORACLE_VERSION = "track1-oracle-v1"


def wrap64(*vals: np.ndarray | int) -> np.ndarray:
    """Wrapping signed-int64 view of uint64 arithmetic."""
    acc = np.uint64(0)
    started = False
    for v in vals:
        u = np.asarray(v, dtype=np.uint64)
        acc = u if not started else acc + u
        started = True
    return acc.view(np.int64)


def _horner_y(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """y = ((a*3 + 5)*a + 7)*a + b  (wrapping i64)."""
    x = a.astype(np.uint64, copy=False)
    y = ((x * np.uint64(3) + np.uint64(5)) * x + np.uint64(7)) * x + b.astype(
        np.uint64, copy=False
    )
    return y.view(np.int64)


def _proj_3a_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint64) * np.uint64(3) + b.astype(np.uint64)).view(np.int64)


def run_oracle(workload: str, ds: Dataset) -> bytes:
    a, b, c = ds.a, ds.b, ds.c
    n = ds.n
    valid = ds.validity_bool()
    lo, hi, thresh = ds.header.lo, ds.header.hi, ds.header.thresh

    if workload == "W1_numerical":
        y = _horner_y(a, b)
        return encode_result(workload, n, y.astype("<i8").tobytes())

    if workload == "W2_filter":
        keep = valid & (a > lo) & (a < hi)
        compact = np.ascontiguousarray(a[keep], dtype="<i8")
        return encode_result(workload, int(compact.size), compact.tobytes())

    if workload == "W3_cond_arith":
        keep = valid & (a > thresh)
        y = np.zeros(n, dtype=np.int64)
        if np.any(keep):
            y[keep] = _proj_3a_b(a[keep], b[keep])
        return encode_result(workload, n, y.astype("<i8").tobytes())

    if workload == "W4_reduction":
        keep = valid & (a > thresh)
        sel = a[keep]
        count = int(sel.size)
        if count == 0:
            total = np.int64(0)
            mn = np.int64(np.iinfo(np.int64).max)
            mx = np.int64(np.iinfo(np.int64).min)
        else:
            total = sel.astype(np.uint64).sum(dtype=np.uint64).view(np.int64)
            mn = np.int64(sel.min())
            mx = np.int64(sel.max())
        payload = struct.pack("<qqqq", int(total), int(mn), int(mx), count)
        return encode_result(workload, 4, payload)

    if workload == "W5_bitmanip":
        pop = int(np.unpackbits(ds.valid, bitorder="little")[:n].sum())
        unpacked = unpack_u10(ds.packed, n)
        compact = np.ascontiguousarray(unpacked[valid], dtype="<u4")
        return encode_result(
            workload, int(compact.size), compact.tobytes(), extra_u64=pop
        )

    if workload == "W6_compressed":
        page_rows = ds.header.page_rows
        pb = page_bytes(page_rows)
        v_page = page_rows // 8
        pos = 0
        stream = ds.zlib
        parts = []
        for _ in range(ds.header.n_pages):
            if pos + 4 > len(stream):
                raise ValueError("truncated zlib stream")
            clen = struct.unpack_from("<I", stream, pos)[0]
            pos += 4
            page = zlib.decompress(stream[pos : pos + clen])
            pos += clen
            if len(page) != pb:
                raise ValueError(f"page size {len(page)} != {pb}")
            pa = np.frombuffer(page, dtype="<i8", count=page_rows, offset=0)
            pbcol = np.frombuffer(page, dtype="<i8", count=page_rows, offset=page_rows * 8)
            pv = np.frombuffer(
                page, dtype=np.uint8, count=v_page, offset=page_rows * 24
            )
            pvalid = np.unpackbits(pv, bitorder="little")[:page_rows].astype(bool)
            keep = pvalid & (pa > thresh)
            if np.any(keep):
                parts.append(_proj_3a_b(pa[keep], pbcol[keep]))
        if parts:
            compact = np.concatenate(parts).astype("<i8", copy=False)
        else:
            compact = np.zeros(0, dtype="<i8")
        return encode_result(workload, int(compact.size), compact.tobytes())

    raise ValueError(f"unknown workload {workload!r}")
