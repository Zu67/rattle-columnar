#!/usr/bin/env python3
"""CLI runner for Python data-engine baselines (same protocol as native binaries)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow `python3 baselines/engines/runner.py` from the repo root.
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from rattle_native_bench.baselines.engines.impls import (  # noqa: E402
    KERNELS,
    _engine_versions,
    run_engine,
)
from rattle_native_bench.datasets.format import load_dataset  # noqa: E402


def _vmhwm_kb() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        return -1
    return -1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True, choices=sorted(KERNELS))
    p.add_argument("--workload", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--trials", type=int, default=15)
    args = p.parse_args()

    vers = _engine_versions()
    if str(vers.get(args.engine, "")).startswith("MISSING"):
        print(json.dumps({
            "status": "SKIPPED",
            "reason": f"{args.engine} not installed",
            "engines": vers,
        }))
        return 0

    ds = load_dataset(Path(args.dataset))
    blob = b""
    samples = []
    for r in range(args.warmup + args.trials):
        t0 = time.perf_counter_ns()
        blob = run_engine(args.engine, args.workload, ds)
        dt = time.perf_counter_ns() - t0
        if r >= args.warmup:
            samples.append(float(dt))
    Path(args.output).write_bytes(blob)
    print(json.dumps({
        "status": "ok",
        "isa": args.engine,
        "inflater": "python-zlib",
        "count": int.from_bytes(blob[:8], "little"),
        "extra": int.from_bytes(blob[8:16], "little"),
        "vmhwm_kb": _vmhwm_kb(),
        "ru_maxrss_kb": -1,
        "ns": samples,
        "engine_version": vers[args.engine],
        "engines": vers,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
