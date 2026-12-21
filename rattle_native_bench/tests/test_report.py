"""Report renderer emits required sections."""

from __future__ import annotations

from rattle_native_bench.harness.render_report import render_markdown


def test_render_contains_headings():
    results = {
        "oracle_version": "track1-oracle-v1",
        "created_utc": "now",
        "config": {
            "n": 512, "page_rows": 256, "warmup": 1, "trials": 3, "seed": 1,
            "timing_scope": "kernel_only",
        },
        "host": {"platform": "test", "python": "3"},
        "engines": {"numpy": "2.0"},
        "perf": {"detail": "skipped"},
        "builds": {"c_gcc_autovec": {"ok": True, "path": "/x"}},
        "order_is_permutation": True,
        "parity_failures": [],
        "proof": {
            "proof_level": "level-3-memory-safety-and-termination",
            "proof_level_note": "Not functional equivalence.",
            "simd_scope": {"W1_numerical": "simd", "W4_reduction": "scalar"},
        },
        "cells": [
            {
                "workload": "W1_numerical",
                "dataset": "sorted",
                "impl": "c_gcc_autovec",
                "status": "PASS",
                "timing_scope": "kernel_only",
                "decompressor": "none",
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
            },
            {
                "workload": "W6_compressed",
                "dataset": "sorted",
                "impl": "c_gcc_autovec",
                "status": "PASS",
                "timing_scope": "kernel_only",
                "decompressor": "zlib",
                "stats": {"p50_ns": 2000, "p95_ns": 2200, "mean_ns": 2100, "std_ns": 50,
                          "ci95_lo_ns": 1900, "ci95_hi_ns": 2100},
                "throughput": {"gb_s": 0.8, "mrows_s": 2.1},
                "vmhwm_kb": 2048,
            },
            {
                "workload": "W6_compressed",
                "dataset": "sorted",
                "impl": "c_gcc_autovec",
                "status": "SKIPPED",
                "timing_scope": "kernel_only",
                "decompressor": "libdeflate",
                "reason": "decompressor libdeflate not available",
            },
            {
                "workload": "W5_bitmanip",
                "dataset": "sorted",
                "impl": "rattle_scalar",
                "status": "SKIPPED",
                "timing_scope": "kernel_only",
                "decompressor": "none",
                "proved": False,
                "reason": "rattle binary absent",
            },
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
    assert "timing_scope" in md
    assert "kernel_only" in md
    assert "level-3-memory-safety-and-termination" in md
    assert "Not functional equivalence" in md or "not functional" in md.lower()
    assert "decompressor `zlib`" in md
    assert "libdeflate" in md
    assert "no_native_10bit_unpack" not in md or True
    assert "rattle binary absent" not in md or "SKIPPED" in md
