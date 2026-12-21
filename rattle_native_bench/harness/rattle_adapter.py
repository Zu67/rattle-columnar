#!/usr/bin/env python3
"""Run a Track-1 Rattle worker against an .rtnb dataset via the stdin protocol."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from rattle_native_bench.datasets.format import load_dataset  # noqa: E402

WL_ID = {
    "W1_numerical": 1,
    "W2_filter": 2,
    "W3_cond_arith": 3,
    "W4_reduction": 4,
    "W5_bitmanip": 5,
    "W6_compressed": 6,
}


def _payload(ds, workload: str) -> bytes:
    hdr = struct.pack(
        "<QqqqQQ",
        ds.n,
        ds.header.lo,
        ds.header.hi,
        ds.header.thresh,
        WL_ID[workload],
        ds.header.page_rows,
    )
    return (
        hdr
        + ds.a.astype("<i8").tobytes()
        + ds.b.astype("<i8").tobytes()
        + ds.c.astype("<i8").tobytes()
        + bytes(ds.valid)
        + bytes(ds.packed)
        + struct.pack("<Q", len(ds.zlib))
        + ds.zlib
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bin", required=True)
    p.add_argument("--workload", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--trials", type=int, default=3)
    args = p.parse_args()

    ds = load_dataset(Path(args.dataset))
    blob = _payload(ds, args.workload)
    samples = []
    last = b""
    for r in range(args.warmup + args.trials):
        t0 = time.perf_counter_ns()
        proc = subprocess.run(
            [args.bin],
            input=blob,
            capture_output=True,
            timeout=120,
        )
        dt = time.perf_counter_ns() - t0
        if proc.returncode != 0:
            print(json.dumps({
                "status": "FAIL",
                "reason": f"rattle worker exit {proc.returncode}",
            }))
            return 1
        last = proc.stdout
        if r >= args.warmup:
            samples.append(float(dt))
    Path(args.output).write_bytes(last)
    print(json.dumps({
        "status": "ok",
        "isa": "rattle",
        "inflater": "zip::decompress",
        "count": int.from_bytes(last[:8], "little") if len(last) >= 8 else 0,
        "extra": int.from_bytes(last[8:16], "little") if len(last) >= 16 else 0,
        "vmhwm_kb": -1,
        "ns": samples,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
