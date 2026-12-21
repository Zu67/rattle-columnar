"""Statistical summaries: p50, p95, mean, std, 95% bootstrap CI on the median."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def summarize(samples_ns: Sequence[float], n_boot: int = 2000, seed: int = 0) -> dict:
    arr = np.asarray(list(samples_ns), dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "p50_ns": None,
            "p95_ns": None,
            "mean_ns": None,
            "std_ns": None,
            "ci95_lo_ns": None,
            "ci95_hi_ns": None,
        }
    p50 = float(np.median(arr))
    p95 = float(np.percentile(arr, 95))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    lo, hi = bootstrap_median_ci(arr, n_boot=n_boot, seed=seed)
    return {
        "n": int(arr.size),
        "p50_ns": p50,
        "p95_ns": p95,
        "mean_ns": mean,
        "std_ns": std,
        "ci95_lo_ns": lo,
        "ci95_hi_ns": hi,
    }


def bootstrap_median_ci(
    samples: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = samples.size
    meds = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        draw = rng.choice(samples, size=n, replace=True)
        meds[i] = np.median(draw)
    lo = float(np.percentile(meds, 100 * (alpha / 2)))
    hi = float(np.percentile(meds, 100 * (1 - alpha / 2)))
    return lo, hi


def throughput(p50_ns: float | None, nbytes: int, nrows: int) -> dict:
    if not p50_ns or p50_ns <= 0:
        return {"gb_s": None, "mrows_s": None}
    sec = p50_ns * 1e-9
    return {
        "gb_s": (nbytes / sec) / 1e9,
        "mrows_s": (nrows / sec) / 1e6,
    }
