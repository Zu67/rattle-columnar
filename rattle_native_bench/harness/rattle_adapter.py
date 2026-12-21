#!/usr/bin/env python3
"""Run a Track-1 Rattle worker over the persistent stdin/stdout protocol.

The worker is spawned **once**. The dataset is piped **once**. Warmup and
timed trials are GO/ACK round-trips over pre-loaded buffers — no process
spawn and no full data pipe per trial. The result blob is dumped after the
loop (serialization is outside the timer), matching C `main`.
"""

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

CMD_GO = b"\x01"
CMD_DUMP = b"\x02"
ACK = 0xA5
READY = 0xA4


def _payload(ds, workload: str, warmup: int, trials: int) -> bytes:
    hdr = struct.pack(
        "<QqqqQQQQ",
        ds.n,
        ds.header.lo,
        ds.header.hi,
        ds.header.thresh,
        WL_ID[workload],
        ds.header.page_rows,
        warmup,
        trials,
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


def _payload_nbytes(workload: str, count: int) -> int:
    if workload == "W4_reduction":
        return 32
    if workload == "W5_bitmanip":
        return count * 4
    return count * 8


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bin", required=True)
    p.add_argument("--workload", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--trials", type=int, default=3)
    args = p.parse_args()

    decomp = "rattle_zip" if args.workload == "W6_compressed" else "none"
    ds = load_dataset(Path(args.dataset))
    blob = _payload(ds, args.workload, args.warmup, args.trials)

    proc = subprocess.Popen(
        [args.bin],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(blob)
        proc.stdin.flush()
        ready = _read_exact(proc.stdout, 1)
        if len(ready) != 1 or ready[0] != READY:
            err = (proc.stderr.read() if proc.stderr else b"")[:400]
            print(json.dumps({
                "status": "FAIL",
                "reason": f"rattle worker missing READY (got {ready!r}) {err!r}",
                "timing_scope": "kernel_only",
                "decompressor": decomp,
            }))
            proc.kill()
            return 1

        samples = []
        for r in range(args.warmup + args.trials):
            t0 = time.perf_counter_ns()
            proc.stdin.write(CMD_GO)
            proc.stdin.flush()
            ack = _read_exact(proc.stdout, 1)
            dt = time.perf_counter_ns() - t0
            if len(ack) != 1 or ack[0] != ACK:
                print(json.dumps({
                    "status": "FAIL",
                    "reason": f"rattle worker missing ACK on trial {r}",
                    "timing_scope": "kernel_only",
                    "decompressor": decomp,
                }))
                proc.kill()
                return 1
            if r >= args.warmup:
                samples.append(float(dt))

        proc.stdin.write(CMD_DUMP)
        proc.stdin.flush()
        proc.stdin.close()
        meta = _read_exact(proc.stdout, 16)
        if len(meta) != 16:
            print(json.dumps({
                "status": "FAIL",
                "reason": "rattle worker truncated DUMP header",
                "timing_scope": "kernel_only",
                "decompressor": decomp,
            }))
            proc.kill()
            return 1
        count = int.from_bytes(meta[:8], "little")
        extra = int.from_bytes(meta[8:16], "little")
        pay_n = _payload_nbytes(args.workload, count)
        payload = _read_exact(proc.stdout, pay_n) if pay_n else b""
        rc = proc.wait(timeout=30)
        if rc != 0:
            err = (proc.stderr.read() if proc.stderr else b"")[:400]
            print(json.dumps({
                "status": "FAIL",
                "reason": f"rattle worker exit {rc} {err!r}",
                "timing_scope": "kernel_only",
                "decompressor": decomp,
            }))
            return 1
    except Exception as e:  # noqa: BLE001
        try:
            proc.kill()
        except OSError:
            pass
        print(json.dumps({
            "status": "FAIL",
            "reason": f"rattle adapter: {e}",
            "timing_scope": "kernel_only",
            "decompressor": decomp,
        }))
        return 1

    last = meta + payload
    Path(args.output).write_bytes(last)
    print(json.dumps({
        "status": "ok",
        "isa": "rattle",
        "inflater": "rattle_zip",
        "decompressor": decomp,
        "timing_scope": "kernel_only",
        "count": count,
        "extra": extra,
        "vmhwm_kb": -1,
        "ru_maxrss_kb": -1,
        "ns": samples,
        "proof_level": "level-3-memory-safety-and-termination",
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
