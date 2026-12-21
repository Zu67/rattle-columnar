"""Bootstrap CI and summary invariants."""

from __future__ import annotations

import numpy as np

from rattle_native_bench.harness.stats import bootstrap_median_ci, summarize, throughput


def test_p50_le_p95():
    s = summarize([10, 20, 30, 40, 100], n_boot=200, seed=0)
    assert s["p50_ns"] <= s["p95_ns"]
    assert s["mean_ns"] > 0
    assert s["std_ns"] >= 0


def test_ci_contains_median():
    rng = np.random.default_rng(0)
    samples = rng.normal(1000, 10, size=50)
    s = summarize(samples, n_boot=500, seed=1)
    assert s["ci95_lo_ns"] <= s["p50_ns"] <= s["ci95_hi_ns"]


def test_bootstrap_empty_safe():
    s = summarize([], n_boot=10)
    assert s["n"] == 0
    assert s["p50_ns"] is None


def test_throughput():
    t = throughput(1e6, nbytes=1_000_000, nrows=1_000_000)  # 1 ms
    assert abs(t["gb_s"] - 1.0) < 1e-9
    assert abs(t["mrows_s"] - 1000.0) < 1e-6
