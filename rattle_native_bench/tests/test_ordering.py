"""Randomized cell order is a seeded permutation."""

from __future__ import annotations

import random

from rattle_native_bench.datasets.format import WORKLOADS
from rattle_native_bench.datasets.format import DATASET_KINDS


def _cells(impls=("c", "rust", "numpy")):
    return [(w, d, i) for w in WORKLOADS for d in DATASET_KINDS for i in impls]


def test_shuffle_is_permutation():
    cells = _cells()
    rng = random.Random(0xC0FFEE)
    order = list(range(len(cells)))
    rng.shuffle(order)
    seen = [cells[i] for i in order]
    assert sorted(seen) == sorted(cells)
    assert len(set(seen)) == len(cells)


def test_low_entropy_dataset_stem():
    assert "low_entropy_n512".rsplit("_n", 1)[0] == "low_entropy"
    assert "splitmix64_n512".rsplit("_n", 1)[0] == "splitmix64"


def test_seed_reproducible():
    def run(seed):
        rng = random.Random(seed)
        order = list(range(20))
        rng.shuffle(order)
        return order

    assert run(1) == run(1)
    assert run(1) != run(2)
