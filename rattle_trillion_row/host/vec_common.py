"""Vectorized (numpy) SplitMix64 generation + exact Track 6 reductions.

Used by the host-box Spark runner and the vectorized library baselines.
Semantics are identical to common.py (checked against the oracle in tests).
"""
from __future__ import annotations

import numpy as np

U = np.uint64
MASK = U(0xFFFFFFFFFFFFFFFF)
GOLDEN = U(0x9E3779B97F4A7C15)
C1 = U(0xBF58476D1CE4E5B9)
C2 = U(0x94D049BB133111EB)


def splitmix(z):
    z = z.astype(U)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> U(30))) * C1
        z = (z ^ (z >> U(27))) * C2
        return z ^ (z >> U(31))


def lane(rows, k: int):
    with np.errstate(over="ignore"):
        return splitmix(rows.astype(U) * U(4) + U(k) + GOLDEN)


def columns(rows):
    """rows: uint64 array of (value) row indices. Returns a, b, c (int64), c32 (int64), valid (bool)."""
    a = lane(rows, 0).view(np.int64)
    b = lane(rows, 1).view(np.int64)
    lu2 = lane(rows, 2)
    c = lu2.view(np.int64)
    c32 = (lu2 & U(0xFFFFFFFF)).astype(np.int64)
    c32 = np.where(c32 >= (1 << 31), c32 - (1 << 32), c32)
    valid = (lane(rows, 3) & U(7)) != 0
    return a, b, c, c32, valid


def digest_rows(idx, proj):
    with np.errstate(over="ignore"):
        mixed = idx.astype(U) ^ proj.astype(U)
        return splitmix(mixed + GOLDEN)


def xor_reduce(x) -> int:
    return int(np.bitwise_xor.reduce(x.astype(U))) if len(x) else 0


class VAcc:
    def __init__(self):
        self.count = 0
        self.sum = 0
        self.min_v = None
        self.max_v = None
        self.digest = 0
        self.idx_xor = 0
        self.rows_seen = 0

    def add_chunk(self, logical_idx, keep, proj):
        self.rows_seen += len(logical_idx)
        self.idx_xor ^= xor_reduce(logical_idx)
        k_idx = logical_idx[keep]
        k_proj = proj[keep]
        n = len(k_idx)
        if n == 0:
            return
        self.count += n
        self.sum += int(k_proj.astype(object).sum())
        mn, mx = int(k_proj.min()), int(k_proj.max())
        self.min_v = mn if self.min_v is None else min(self.min_v, mn)
        self.max_v = mx if self.max_v is None else max(self.max_v, mx)
        self.digest ^= xor_reduce(digest_rows(k_idx, k_proj))

    def merge_tuple(self, t):
        count, s, mn, mx, dg, ix, rs = t
        self.count += count
        self.sum += s
        if mn is not None:
            self.min_v = mn if self.min_v is None else min(self.min_v, mn)
        if mx is not None:
            self.max_v = mx if self.max_v is None else max(self.max_v, mx)
        self.digest ^= dg
        self.idx_xor ^= ix
        self.rows_seen += rs

    def as_tuple(self):
        return (self.count, self.sum, self.min_v, self.max_v, self.digest, self.idx_xor, self.rows_seen)

    def as_dict(self):
        su = self.sum & ((1 << 128) - 1)
        return {
            "count": self.count,
            "sum_i128": str(self.sum),
            "sum_lo": su & ((1 << 64) - 1),
            "sum_hi": su >> 64,
            "min": self.min_v,
            "max": self.max_v,
            "digest": f"{self.digest:016x}",
            "idx_xor": f"{self.idx_xor:016x}",
            "rows_seen": self.rows_seen,
        }


def project_np(cat, a, b, c32):
    with np.errstate(over="ignore"):
        p_ab = (a.astype(U) * U(3) + b.astype(U)).view(np.int64)
        if cat != "C":
            return p_ab
        p_neg = (a.astype(U) - c32.astype(U)).view(np.int64)
        return np.where(a > 0, p_ab, p_neg)


def mask_np(cat, a, c, valid, sel):
    if cat != "C":
        return (a > 100) & (c < 500) & valid
    return ((a.view(U) % U(10000)) < U(sel)) & valid
