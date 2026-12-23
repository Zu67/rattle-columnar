"""Locked Python reference oracle. Bit-for-bit source of SHA-256 parity.

Implements the Level-5 functional spec exactly: overflow-safe wrapping
arithmetic, Arrow LSB-first validity, stable compaction order, sticky overflow.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rattle_verified_search.spec.lock import sha256_bytes, verify_spec_integrity
from rattle_verified_search.spec.metadata import (
    AFFINE_SCALE,
    A_LO,
    C_HI,
    FILTERED_AFFINE_ID,
    MASKED_REDUCTION_ID,
    SELECT_BIT,
)

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


def wrapping_i64(x: int) -> int:
    return ((x + (1 << 63)) % (1 << 64)) - (1 << 63)


def overflowing_mul(a: int, b: int) -> tuple[int, bool]:
    prod = a * b
    wrapped = wrapping_i64(prod)
    return wrapped, prod != wrapped


def overflowing_add(a: int, b: int) -> tuple[int, bool]:
    s = a + b
    wrapped = wrapping_i64(s)
    return wrapped, s != wrapped


def overflowing_mul3_add(ai: int, bi: int) -> tuple[int, bool]:
    t, o1 = overflowing_mul(ai, AFFINE_SCALE)
    r, o2 = overflowing_add(t, bi)
    return r, o1 or o2


def overflowing_mul3_add_strength_reduced(ai: int, bi: int) -> tuple[int, bool]:
    """Identity: 3*x == (x+x)+x, with the same wrapping overflow flags."""
    t, o1 = overflowing_add(ai, ai)
    t2, o2 = overflowing_add(t, ai)
    r, o3 = overflowing_add(t2, bi)
    return r, o1 or o2 or o3


def bitmap_is_valid(bitmap: Sequence[int] | bytes, idx: int) -> bool:
    byte = bitmap[idx >> 3]
    return ((byte >> (idx & 7)) & 1) != 0


def pack_validity(n: int, null_rate: float, rng) -> bytes:
    """LSB-first packed bitmap; bit=1 means valid. null_rate in [0,1]."""
    nbytes = (n + 7) // 8
    buf = bytearray(nbytes)
    for i in range(n):
        valid = rng.random() >= null_rate
        if valid:
            buf[i >> 3] |= 1 << (i & 7)
    return bytes(buf)


@dataclass(frozen=True)
class AffineOutput:
    count: int
    values: tuple[int, ...]
    valid: tuple[int, ...]

    def to_bytes(self) -> bytes:
        return (
            struct.pack("<I", self.count)
            + struct.pack(f"<{self.count}q", *self.values)
            + bytes(self.valid)
        )

    def sha256(self) -> str:
        return sha256_bytes(self.to_bytes())


@dataclass(frozen=True)
class ReduceOutput:
    acc: int
    ovf: int

    def to_bytes(self) -> bytes:
        return struct.pack("<q", self.acc) + bytes([self.ovf & 1])

    def sha256(self) -> str:
        return sha256_bytes(self.to_bytes())


def affine_row_matches(ai: int, ci: int, b_valid: Sequence[int] | bytes, i: int) -> bool:
    return ai > A_LO and ci < C_HI and bitmap_is_valid(b_valid, i)


def filtered_affine_oracle(
    a: Sequence[int],
    b: Sequence[int],
    c: Sequence[int],
    b_valid: Sequence[int] | bytes,
) -> AffineOutput:
    n = len(a)
    if not (len(b) == len(c) == n):
        raise ValueError("column length mismatch")
    if n > len(b_valid) * 8:
        raise ValueError("validity bitmap too short")
    values: list[int] = []
    valid: list[int] = []
    for i in range(n):
        if affine_row_matches(a[i], c[i], b_valid, i):
            val, ovf = overflowing_mul3_add(a[i], b[i])
            values.append(val)
            valid.append(0 if ovf else 1)
    return AffineOutput(count=len(values), values=tuple(values), valid=tuple(valid))


def reduce_row_selected(
    a_valid: Sequence[int] | bytes,
    b_valid: Sequence[int] | bytes,
    flags: Sequence[int],
    i: int,
) -> bool:
    return (
        bitmap_is_valid(a_valid, i)
        and bitmap_is_valid(b_valid, i)
        and (flags[i] & SELECT_BIT) != 0
    )


def masked_dot_oracle(
    a: Sequence[int],
    b: Sequence[int],
    a_valid: Sequence[int] | bytes,
    b_valid: Sequence[int] | bytes,
    flags: Sequence[int],
) -> ReduceOutput:
    n = len(a)
    if not (len(b) == len(flags) == n):
        raise ValueError("column length mismatch")
    acc = 0
    ovf = 0
    for i in range(n):
        if reduce_row_selected(a_valid, b_valid, flags, i):
            prod, o1 = overflowing_mul(a[i], b[i])
            acc, o2 = overflowing_add(acc, prod)
            if o1 or o2:
                ovf = 1
    return ReduceOutput(acc=acc, ovf=ovf)


def load_acceptance(spec_id: str, spec_root: Path | None = None) -> dict:
    verify_spec_integrity(spec_root)
    from rattle_verified_search.spec.lock import spec_root as _root

    base = _root(spec_root)
    if spec_id == FILTERED_AFFINE_ID:
        path = base / "filtered_affine" / "acceptance.json"
    elif spec_id == MASKED_REDUCTION_ID:
        path = base / "masked_reduction" / "acceptance.json"
    else:
        raise KeyError(spec_id)
    return json.loads(path.read_text(encoding="utf-8"))


def check_acceptance_self_test(spec_id: str, spec_root: Path | None = None) -> None:
    acc = load_acceptance(spec_id, spec_root)
    st = acc["self_test"]
    if spec_id == FILTERED_AFFINE_ID:
        out = filtered_affine_oracle(st["a"], st["b"], st["c"], st["b_valid"])
        if out.count != st["expected_count"]:
            raise AssertionError(f"count {out.count} != {st['expected_count']}")
        if list(out.values) != st["expected_out"]:
            raise AssertionError(f"values {out.values} != {st['expected_out']}")
        if list(out.valid) != st["expected_valid"]:
            raise AssertionError(f"valid {out.valid} != {st['expected_valid']}")
    elif spec_id == MASKED_REDUCTION_ID:
        out = masked_dot_oracle(
            st["a"], st["b"], st["a_valid"], st["b_valid"], st["flags"]
        )
        if out.acc != st["expected_acc"] or out.ovf != st["expected_ovf"]:
            raise AssertionError(f"reduce {out} != {st['expected_acc']}/{st['expected_ovf']}")
    else:
        raise KeyError(spec_id)
    check_overflow_self_test(spec_id, spec_root, acc=acc)


def check_overflow_self_test(
    spec_id: str,
    spec_root: Path | None = None,
    *,
    acc: dict | None = None,
) -> None:
    """F-105: locked `overflow_self_test` vectors must fire sticky i64 overflow."""
    if acc is None:
        acc = load_acceptance(spec_id, spec_root)
    ov = acc.get("overflow_self_test")
    if not ov:
        raise AssertionError(f"{spec_id} missing overflow_self_test in acceptance.json")
    if spec_id == FILTERED_AFFINE_ID:
        out = filtered_affine_oracle(ov["a"], ov["b"], ov["c"], ov["b_valid"])
        if out.count < 1:
            raise AssertionError("overflow_self_test produced no matching rows")
        if any(v != 0 for v in out.valid):
            raise AssertionError(
                f"overflow_self_test expected out_valid==0 (overflow), got {out.valid}"
            )
    elif spec_id == MASKED_REDUCTION_ID:
        out = masked_dot_oracle(
            ov["a"], ov["b"], ov["a_valid"], ov["b_valid"], ov["flags"]
        )
        if out.ovf != 1:
            raise AssertionError(
                f"overflow_self_test expected sticky ovf=1, got acc={out.acc} ovf={out.ovf}"
            )
    else:
        raise KeyError(spec_id)


def sha256_int_seq(xs: Sequence[int], width: int = 8) -> str:
    h = hashlib.sha256()
    fmt = "<q" if width == 8 else "<i"
    for x in xs:
        h.update(struct.pack(fmt, x))
    return h.hexdigest()
