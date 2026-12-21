"""Deterministic workload synthesis with explicit feature signatures."""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass
from typing import Sequence

from rattle_verified_search.bench.oracle import pack_validity
from rattle_verified_search.spec.metadata import A_LO, C_HI, FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import EntropyClass, WorkloadSignature

SELECTIVITY_BUCKETS = {
    "low": 0.05,
    "mid": 0.20,
    "high": 0.80,
}
NULL_BUCKETS = {
    "none": 0.0,
    "20pct": 0.20,
    "50pct": 0.50,
}


def bucket_selectivity(sel: float) -> str:
    best = min(SELECTIVITY_BUCKETS, key=lambda k: abs(SELECTIVITY_BUCKETS[k] - sel))
    return best


def bucket_null_rate(rate: float) -> str:
    best = min(NULL_BUCKETS, key=lambda k: abs(NULL_BUCKETS[k] - rate))
    return best


@dataclass(frozen=True)
class AffineWorkload:
    a: tuple[int, ...]
    b: tuple[int, ...]
    c: tuple[int, ...]
    b_valid: bytes
    signature: WorkloadSignature

    @property
    def n(self) -> int:
        return len(self.a)

    def to_bytes(self) -> bytes:
        n = self.n
        return (
            struct.pack("<I", n)
            + struct.pack(f"<{n}q", *self.a)
            + struct.pack(f"<{n}q", *self.b)
            + struct.pack(f"<{n}q", *self.c)
            + self.b_valid
        )

    def bytes_touched(self) -> int:
        return self.n * 8 * 3 + len(self.b_valid)


@dataclass(frozen=True)
class ReduceWorkload:
    a: tuple[int, ...]
    b: tuple[int, ...]
    a_valid: bytes
    b_valid: bytes
    flags: tuple[int, ...]
    signature: WorkloadSignature

    @property
    def n(self) -> int:
        return len(self.a)

    def to_bytes(self) -> bytes:
        n = self.n
        return (
            struct.pack("<I", n)
            + struct.pack(f"<{n}q", *self.a)
            + struct.pack(f"<{n}q", *self.b)
            + self.a_valid
            + self.b_valid
            + bytes(self.flags)
        )

    def bytes_touched(self) -> int:
        return self.n * 8 * 2 + len(self.a_valid) + len(self.b_valid) + len(self.flags)


def _draw_i64(rng: random.Random, lo: int, hi: int) -> int:
    return rng.randint(lo, hi)


def _entropy_index(i: int, n: int, rng: random.Random, entropy: EntropyClass) -> float:
    if entropy is EntropyClass.TILED:
        return ((i // 32) % 2) * 0.9 + 0.05
    if entropy is EntropyClass.SKEWED:
        return (i / max(n, 1)) ** 2
    return rng.random()


def generate_affine_workload(
    *,
    size: int,
    seed: int,
    selectivity: float = 0.20,
    null_rate: float = 0.20,
    entropy: EntropyClass = EntropyClass.RANDOM,
) -> AffineWorkload:
    rng = random.Random(seed)
    a: list[int] = []
    b: list[int] = []
    c: list[int] = []
    for i in range(size):
        u = _entropy_index(i, size, rng, entropy)
        # Target selectivity via a>100 and c<500 jointly, then nulls knock some out.
        pass_pred = u < selectivity / max(1.0 - null_rate, 1e-6)
        if pass_pred:
            a.append(_draw_i64(rng, A_LO + 1, A_LO + 5000))
            c.append(_draw_i64(rng, C_HI - 5000, C_HI - 1))
        else:
            if rng.random() < 0.5:
                a.append(_draw_i64(rng, A_LO - 5000, A_LO))
                c.append(_draw_i64(rng, C_HI - 5000, C_HI + 5000))
            else:
                a.append(_draw_i64(rng, A_LO + 1, A_LO + 5000))
                c.append(_draw_i64(rng, C_HI, C_HI + 5000))
        b.append(_draw_i64(rng, -10_000, 10_000))
    b_valid = pack_validity(size, null_rate, rng)
    sig = WorkloadSignature(
        spec_id=FILTERED_AFFINE_ID,
        size=size,
        selectivity_bucket=bucket_selectivity(selectivity),
        null_rate_bucket=bucket_null_rate(null_rate),
        entropy_class=entropy,
        seed=seed,
    )
    return AffineWorkload(tuple(a), tuple(b), tuple(c), b_valid, sig)


def generate_reduce_workload(
    *,
    size: int,
    seed: int,
    selectivity: float = 0.20,
    null_rate: float = 0.20,
    entropy: EntropyClass = EntropyClass.RANDOM,
) -> ReduceWorkload:
    rng = random.Random(seed)
    a: list[int] = []
    b: list[int] = []
    flags: list[int] = []
    for i in range(size):
        u = _entropy_index(i, size, rng, entropy)
        a.append(_draw_i64(rng, -2000, 2000))
        b.append(_draw_i64(rng, -2000, 2000))
        flags.append(1 if u < selectivity / max(1.0 - null_rate, 1e-6) else 0)
    a_valid = pack_validity(size, null_rate, rng)
    b_valid = pack_validity(size, null_rate, rng)
    sig = WorkloadSignature(
        spec_id=MASKED_REDUCTION_ID,
        size=size,
        selectivity_bucket=bucket_selectivity(selectivity),
        null_rate_bucket=bucket_null_rate(null_rate),
        entropy_class=entropy,
        seed=seed,
    )
    return ReduceWorkload(tuple(a), tuple(b), a_valid, b_valid, tuple(flags), sig)


def generate_held_out_workloads(
    spec_id: str,
    *,
    base_seed: int = 99_991,
) -> list[AffineWorkload | ReduceWorkload]:
    """Fresh held-out shapes: different seeds, sizes, selectivities, entropy."""
    configs = [
        (4096, 0.05, 0.00, EntropyClass.RANDOM, base_seed + 1),
        (8192, 0.20, 0.20, EntropyClass.SKEWED, base_seed + 2),
        (16384, 0.80, 0.50, EntropyClass.TILED, base_seed + 3),
        (8192, 0.05, 0.20, EntropyClass.RANDOM, base_seed + 4),
    ]
    out: list[AffineWorkload | ReduceWorkload] = []
    for size, sel, null, ent, seed in configs:
        if spec_id == FILTERED_AFFINE_ID:
            out.append(
                generate_affine_workload(
                    size=size, seed=seed, selectivity=sel, null_rate=null, entropy=ent
                )
            )
        elif spec_id == MASKED_REDUCTION_ID:
            out.append(
                generate_reduce_workload(
                    size=size, seed=seed, selectivity=sel, null_rate=null, entropy=ent
                )
            )
        else:
            raise KeyError(spec_id)
    return out


SEARCH_WORKLOADS = [
    # (size, selectivity, null_rate, entropy, seed)
    (8192, 0.20, 0.20, EntropyClass.RANDOM, 1),
    (8192, 0.05, 0.00, EntropyClass.TILED, 2),
    (16384, 0.80, 0.20, EntropyClass.RANDOM, 3),
]


def generate_search_workloads(spec_id: str) -> Sequence[AffineWorkload | ReduceWorkload]:
    rows = []
    for size, sel, null, ent, seed in SEARCH_WORKLOADS:
        if spec_id == FILTERED_AFFINE_ID:
            rows.append(
                generate_affine_workload(
                    size=size, seed=seed, selectivity=sel, null_rate=null, entropy=ent
                )
            )
        else:
            rows.append(
                generate_reduce_workload(
                    size=size, seed=seed, selectivity=sel, null_rate=null, entropy=ent
                )
            )
    return rows
