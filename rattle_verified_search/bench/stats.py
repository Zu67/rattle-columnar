"""Deterministic timing statistics: p50, p95, mean, 95% bootstrap CI."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from rattle_verified_search.types import TrialStats


def percentile(sorted_xs: Sequence[float], p: float) -> float:
    if not sorted_xs:
        raise ValueError("empty sample")
    if p <= 0:
        return sorted_xs[0]
    if p >= 100:
        return sorted_xs[-1]
    k = (len(sorted_xs) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return sorted_xs[lo]
    frac = k - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def bootstrap_mean_ci(
    samples: Sequence[float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(samples)
    if n == 0:
        raise ValueError("empty sample")
    means: list[float] = []
    for _ in range(n_boot):
        acc = 0.0
        for _j in range(n):
            acc += samples[rng.randrange(n)]
        means.append(acc / n)
    means.sort()
    lo_i = min(n_boot - 1, max(0, int(math.floor((alpha / 2.0) * n_boot))))
    hi_i = min(n_boot - 1, max(0, int(math.ceil((1.0 - alpha / 2.0) * n_boot) - 1)))
    return means[lo_i], means[hi_i]


def summarize_trials(
    trials_ns: Sequence[float],
    *,
    warmup: int,
    bytes_touched: int,
    rows: int,
    peak_rss_kb: int,
    seed: int = 0,
) -> TrialStats:
    xs = sorted(float(x) for x in trials_ns)
    mean = sum(xs) / len(xs)
    p50 = percentile(xs, 50)
    p95 = percentile(xs, 95)
    lo, hi = bootstrap_mean_ci(xs, seed=seed)
    secs = p50 / 1e9 if p50 > 0 else float("inf")
    gb = (bytes_touched / 1e9) / secs if secs < float("inf") else 0.0
    mrows = (rows / 1e6) / secs if secs < float("inf") else 0.0
    return TrialStats(
        p50_ns=p50,
        p95_ns=p95,
        mean_ns=mean,
        ci95_lo_ns=lo,
        ci95_hi_ns=hi,
        n_trials=len(xs),
        warmup=warmup,
        gb_per_s=gb,
        mrows_per_s=mrows,
        peak_rss_kb=peak_rss_kb,
        trials_ns=tuple(xs),
    )
