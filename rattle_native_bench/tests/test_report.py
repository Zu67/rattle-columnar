"""Report renderer emits required sections."""

from __future__ import annotations

from rattle_native_bench.harness.render_report import render_markdown


def test_render_contains_headings():
    results = {
        "oracle_version": "track1-oracle-v1",
        "created_utc": "now",
        "config": {"n": 512, "page_rows": 256, "warmup": 1, "trials": 3, "seed": 1},
        "host": {"platform": "test", "python": "3"},
        "engines": {"numpy": "2.0"},
        "perf": {"detail": "skipped"},
        "builds": {"c_gcc_autovec": {"ok": True, "path": "/x"}},
        "order_is_permutation": True,
        "parity_failures": [],
        "cells": [
            {
                "workload": "W1_numerical",
                "dataset": "sorted",
                "impl": "c_gcc_autovec",
                "status": "PASS",
                "stats": {
                    "p50_ns": 1000,
                    "p95_ns": 1200,
                    "mean_ns": 1100,
                    "std_ns": 50,
                    "ci95_lo_ns": 900,
                    "ci95_hi_ns": 1100,
                },
                "throughput": {"gb_s": 1.2, "mrows_s": 3.4},
                "vmhwm_kb": 1024,
            }
        ],
    }
    md = render_markdown(results)
    assert "# Track 1" in md
    assert "## W1_numerical" in md
    assert "## Methodology" in md
    assert "PASS" in md
    assert "randomized order" in md.lower()
    assert "bootstrap" in md.lower()
    assert "VmHWM" in md
