"""Track 6 canonical semantics: SplitMix64 generation, fused query, reductions, partitions.

This module is the independent Python/C-oracle specification. Every native kernel
(C, C++20, Rust) and every baseline must match these bit-for-bit.

Query A/B (matches verified Rattle fused_expected):
    WHERE a > 100 AND c < 500 AND b_valid
    PROJECT wrap64(a * 3 + b)

Query C (realistic analytical):
    WHERE ((a as u64) % 10000) < sel_threshold AND b_valid
    PROJECT CASE WHEN a > 0 THEN wrap64(a*3+b) ELSE wrap64(a - sext_i32(c32)) END

NULL bitmap: Arrow LSB-first. b_valid iff (lane3 & 7) != 0  (~12.5% nulls).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

MASK64 = (1 << 64) - 1
MASK128 = (1 << 128) - 1
GOLDEN = 0x9E3779B97F4A7C15
SPLITMIX_C1 = 0xBF58476D1CE4E5B9
SPLITMIX_C2 = 0x94D049BB133111EB
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

PRED_A = 100
PRED_C = 500


def wrap64(x: int) -> int:
    x &= MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


def to_i64(u: int) -> int:
    return wrap64(u)


def to_i32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - (1 << 32) if u >= (1 << 31) else u


def splitmix64_mix(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * SPLITMIX_C1) & MASK64
    z = ((z ^ (z >> 27)) * SPLITMIX_C2) & MASK64
    return (z ^ (z >> 31)) & MASK64


def lane_u64(row: int, lane: int) -> int:
    """Deterministic per-row 4-lane SplitMix64. Never repeats a small buffer."""
    return splitmix64_mix((row * 4 + lane + GOLDEN) & MASK64)


def row_values(row: int) -> Tuple[int, int, int, int, bool]:
    """Return (a_i64, b_i64, c_i64, c_i32, b_valid) for global row index `row`."""
    a = to_i64(lane_u64(row, 0))
    b = to_i64(lane_u64(row, 1))
    c64 = to_i64(lane_u64(row, 2))
    c32 = to_i32(lane_u64(row, 2))
    b_valid = (lane_u64(row, 3) & 7) != 0
    return a, b, c64, c32, b_valid


def bit_valid(bv: bytes | bytearray, i: int) -> bool:
    return ((bv[i >> 3] >> (i & 7)) & 1) != 0


def pack_validity(flags: Sequence[bool]) -> bytes:
    n = len(flags)
    out = bytearray((n + 7) // 8)
    for i, f in enumerate(flags):
        if f:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def row_matches_ab(a: int, c: int, b_valid: bool) -> bool:
    return a > PRED_A and c < PRED_C and b_valid


def row_proj_ab(a: int, b: int) -> int:
    return wrap64(wrap64(a * 3) + b)


def row_matches_c(a: int, b_valid: bool, sel_threshold: int) -> bool:
    return ((a & MASK64) % 10000) < sel_threshold and b_valid


def row_proj_c(a: int, b: int, c32: int) -> int:
    if a > 0:
        return row_proj_ab(a, b)
    return wrap64(a - c32)


def row_digest(idx: int, val: int, is_null: int) -> int:
    mixed = (idx ^ (val & MASK64) ^ ((is_null & 0xFF) << 56)) & MASK64
    return splitmix64_mix((mixed + GOLDEN) & MASK64)


def xor_to(m: int) -> int:
    """0^1^...^m."""
    r = m % 4
    if r == 0:
        return m
    if r == 1:
        return 1
    if r == 2:
        return m + 1
    return 0


def xor_range(n: int) -> int:
    """XOR of all integers in [0, n). Independent partition-coverage check."""
    if n <= 0:
        return 0
    return xor_to(n - 1) & MASK64


def xor_interval(start: int, end: int) -> int:
    if end <= 0 or start >= end:
        return 0
    hi = xor_to(end - 1)
    if start == 0:
        return hi & MASK64
    return (hi ^ xor_to(start - 1)) & MASK64


def split_range(n: int, nthreads: int) -> List[Tuple[int, int]]:
    """Inclusive-exclusive partitions of [0, n) with no gaps, overlaps, or missing rows."""
    if nthreads < 1:
        raise ValueError("nthreads must be >= 1")
    if n < 0:
        raise ValueError("n must be >= 0")
    base = n // nthreads
    rem = n % nthreads
    parts = []
    s = 0
    for t in range(nthreads):
        extra = 1 if t < rem else 0
        e = s + base + extra
        parts.append((s, e))
        s = e
    if s != n:
        raise RuntimeError("partition construction failed")
    return parts


def assert_partitions_cover(parts: Sequence[Tuple[int, int]], n: int) -> None:
    if not parts:
        raise AssertionError("no partitions")
    total = 0
    prev = 0
    for i, (s, e) in enumerate(parts):
        if s != prev:
            raise AssertionError(f"gap or overlap at part {i}: prev_end={prev} start={s}")
        if e < s:
            raise AssertionError(f"empty inverted part {i}: [{s}, {e})")
        total += e - s
        prev = e
    if prev != n or total != n:
        raise AssertionError(f"coverage {total} end={prev} != n={n}")


@dataclass
class Acc:
    count: int = 0
    sum_i128: int = 0
    min_v: int = INT64_MAX
    max_v: int = INT64_MIN
    digest: int = 0
    idx_xor: int = 0
    rows_seen: int = 0

    def update_surviving(self, idx: int, proj: int) -> None:
        self.count += 1
        self.sum_i128 += proj
        if proj < self.min_v:
            self.min_v = proj
        if proj > self.max_v:
            self.max_v = proj
        self.digest = (self.digest ^ row_digest(idx, proj, 0)) & MASK64

    def see_row(self, idx: int) -> None:
        self.rows_seen += 1
        self.idx_xor ^= idx & MASK64

    def merge(self, other: "Acc") -> "Acc":
        out = Acc()
        out.count = self.count + other.count
        out.sum_i128 = self.sum_i128 + other.sum_i128
        out.min_v = min(self.min_v, other.min_v)
        out.max_v = max(self.max_v, other.max_v)
        out.digest = (self.digest ^ other.digest) & MASK64
        out.idx_xor = (self.idx_xor ^ other.idx_xor) & MASK64
        out.rows_seen = self.rows_seen + other.rows_seen
        return out

    def as_dict(self) -> dict:
        s = self.sum_i128
        # two's-complement i128 parts
        su = s & MASK128
        return {
            "count": self.count,
            "sum_i128": str(s),
            "sum_lo": su & MASK64,
            "sum_hi": (su >> 64) & MASK64,
            "min": self.min_v if self.count else None,
            "max": self.max_v if self.count else None,
            "digest": f"{self.digest:016x}",
            "idx_xor": f"{self.idx_xor:016x}",
            "rows_seen": self.rows_seen,
        }


def reduce_range(start: int, end: int, category: str, sel_threshold: int = 1250) -> Acc:
    """Oracle scan of unique rows [start, end) for category A/B (same gen) or C."""
    acc = Acc()
    cat = category.upper()
    for i in range(start, end):
        a, b, c64, c32, b_valid = row_values(i)
        acc.see_row(i)
        if cat in ("A", "B", "AB"):
            if row_matches_ab(a, c64, b_valid):
                acc.update_surviving(i, row_proj_ab(a, b))
        elif cat == "C":
            if row_matches_c(a, b_valid, sel_threshold):
                acc.update_surviving(i, row_proj_c(a, b, c32))
        else:
            raise ValueError(f"unknown category {category}")
    return acc


def reduce_repeated_tile(tile_rows: int, logical_rows: int, category: str = "A", sel_threshold: int = 1250) -> Acc:
    """Category A oracle: unique tile is rows [0, tile_rows); logical index is 0..logical_rows.

    Values come from unique row j = logical_i % tile_rows (repeated buffer).
    Digest mixes the *logical* index so DCE cannot collapse even-repeat XORs to 0.
    """
    if tile_rows <= 0:
        raise ValueError("tile_rows must be > 0")
    acc = Acc()
    cat = category.upper()
    for logical_i in range(logical_rows):
        j = logical_i % tile_rows
        a, b, c64, c32, b_valid = row_values(j)
        acc.see_row(logical_i)
        if cat in ("A", "B", "AB"):
            if row_matches_ab(a, c64, b_valid):
                acc.update_surviving(logical_i, row_proj_ab(a, b))
        else:
            if row_matches_c(a, b_valid, sel_threshold):
                acc.update_surviving(logical_i, row_proj_c(a, b, c32))
    return acc


def materialize_ab(rows: Iterable[int]) -> List[int]:
    out = []
    for i in rows:
        a, b, c64, _c32, b_valid = row_values(i)
        if row_matches_ab(a, c64, b_valid):
            out.append(row_proj_ab(a, b))
    return out


def unique_bytes_ab(n_unique: int) -> int:
    """Uncompressed columnar unique volume: 3*i64 + validity bitmap."""
    return n_unique * 24 + (n_unique + 7) // 8


# --- deliberate-bug oracles (negative controls) --------------------------------

def buggy_gap_partitions(n: int, nthreads: int) -> List[Tuple[int, int]]:
    """Off-by-one gap: last partition starts one row late."""
    parts = split_range(n, nthreads)
    if not parts:
        return parts
    s, e = parts[-1]
    parts[-1] = (s + 1, e)
    return parts


def reduce_range_drop_nulls(start: int, end: int) -> Acc:
    """Dropped NULL mask: treat every row as b_valid=True."""
    acc = Acc()
    for i in range(start, end):
        a, b, c64, _c32, _bv = row_values(i)
        acc.see_row(i)
        if row_matches_ab(a, c64, True):
            acc.update_surviving(i, row_proj_ab(a, b))
    return acc


def reduce_range_signed_mul_no_wrap(start: int, end: int) -> Acc:
    """Wrong overflow/sign: Python unbounded a*3+b instead of wrap64."""
    acc = Acc()
    for i in range(start, end):
        a, b, c64, _c32, b_valid = row_values(i)
        acc.see_row(i)
        if row_matches_ab(a, c64, b_valid):
            acc.update_surviving(i, a * 3 + b)  # not wrap64
    return acc
