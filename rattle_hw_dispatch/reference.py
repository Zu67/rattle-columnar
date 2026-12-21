"""Python golden implementation of the shared filter+project+reduce spec."""

from __future__ import annotations

from dataclasses import dataclass

PRED_A_GT = 100
PRED_C_LT = 500
MASK64 = (1 << 64) - 1


def wrap64(x: int) -> int:
    x &= MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


def bitmap_valid(bv: bytes | bytearray | memoryview, i: int) -> bool:
    return ((bv[i >> 3] >> (i & 7)) & 1) == 1


def row_matches(ai: int, ci: int, bv: bytes | bytearray | memoryview, i: int) -> bool:
    return ai > PRED_A_GT and ci < PRED_C_LT and bitmap_valid(bv, i)


def row_project(ai: int, bi: int) -> int:
    return wrap64(wrap64(ai * 3) + bi)


@dataclass(frozen=True)
class KernelOutput:
    written: int
    values: tuple[int, ...]
    reduce_sum: int

    def digest(self) -> str:
        from rattle_hw_dispatch.metadata import sha256_i64_prefix

        return sha256_i64_prefix(self.values, self.written, self.reduce_sum)


def filter_project_reduce(
    a: list[int] | tuple[int, ...],
    b: list[int] | tuple[int, ...],
    c: list[int] | tuple[int, ...],
    bv: bytes | bytearray | memoryview,
) -> KernelOutput:
    n = len(a)
    if not (len(b) == n and len(c) == n):
        raise ValueError("column length mismatch")
    need = (n + 7) // 8
    if len(bv) < need:
        raise ValueError("validity bitmap too short")
    out: list[int] = []
    acc = 0
    for i in range(n):
        if row_matches(a[i], c[i], bv, i):
            proj = row_project(a[i], b[i])
            out.append(proj)
            acc = wrap64(acc + proj)
    return KernelOutput(written=len(out), values=tuple(out), reduce_sum=acc)
