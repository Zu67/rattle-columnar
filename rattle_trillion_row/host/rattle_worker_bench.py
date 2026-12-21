#!/usr/bin/env python3
"""Benchmark the REAL `rattle verdict -O3` Track 6 worker binary.

The binary (kernels_worker/, crate trillion_kernels) is a static-PIE produced by
`rattle verdict -O3`. It contains the proved per-tile kernels (Categories A/B)
plus an unverified driver. N persistent worker processes are launched with
`--worker req resp`; each owns a contiguous logical range aligned to the
65,536-row chunk where possible. The Python host (unverified orchestration)
writes one request per worker, reads the binary accumulator reply, and merges.

Reports end-to-end wall time (request write -> merged reply) and the
worker-internal wall / kernel / generation times.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import split_range  # noqa: E402

DEFAULT_BIN = ROOT / "work" / "trillion_worker" / "trillion_kernels"
KEYS = ["count", "sum_lo", "sum_hi", "min_v", "max_v", "digest", "idx_xor", "rows_seen",
        "kernel_ns", "gen_ns", "mismatch", "wall_ns"]


def decode(b: bytes) -> dict:
    if len(b) != 4 + 96 or b[:4] != b"TRC6":
        raise RuntimeError(f"bad worker reply ({len(b)} bytes, head={b[:8]!r})")
    d = dict(zip(KEYS, struct.unpack("<12Q", b[4:])))
    s = (d["sum_hi"] << 64) | d["sum_lo"]
    d["sum"] = s - (1 << 128) if s >= (1 << 127) else s
    for k in ("min_v", "max_v"):
        d[k] = d[k] - (1 << 64) if d[k] >= (1 << 63) else d[k]
    return d


def align_parts(n: int, t: int, chunk: int):
    if n < chunk * t:
        return split_range(n, t)
    parts = []
    total_chunks = n // chunk
    base, rem = divmod(total_chunks, t)
    s = 0
    for i in range(t):
        c = base + (1 if i < rem else 0)
        e = s + c * chunk
        parts.append((s, e))
        s = e
    parts[-1] = (parts[-1][0], n)
    return parts


class Pool:
    def __init__(self, binary: Path, n: int):
        self.dir = tempfile.TemporaryDirectory(prefix="t6-rattle-")
        self.ws = []
        for i in range(n):
            req = Path(self.dir.name) / f"req{i}.fifo"
            resp = Path(self.dir.name) / f"resp{i}.fifo"
            os.mkfifo(req)
            os.mkfifo(resp)
            p = subprocess.Popen([str(binary), "--worker", str(req), str(resp)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self.ws.append((p, req, resp))
        time.sleep(0.05)

    def run(self, cat, parts, variant, tile, sel):
        replies = []
        t0 = time.perf_counter()
        for (p, req, resp), (s, e) in zip(self.ws, parts):
            fd = os.open(req, os.O_WRONLY)
            os.write(fd, f"{cat} {s} {e} {variant} {tile} {sel}\n".encode())
            os.close(fd)
        for (p, req, resp) in self.ws[: len(parts)]:
            fd = os.open(resp, os.O_RDONLY)
            buf = b""
            while True:
                piece = os.read(fd, 1 << 16)
                if not piece:
                    break
                buf += piece
            os.close(fd)
            replies.append(decode(buf))
        wall = time.perf_counter() - t0
        return replies, wall

    def close(self):
        for p, req, resp in self.ws:
            if p.poll() is None:
                try:
                    fd = os.open(req, os.O_WRONLY)
                    os.write(fd, b"QUIT")
                    os.close(fd)
                    p.wait(timeout=5)
                except Exception:
                    p.kill()
        self.dir.cleanup()


def rss_kb(pids):
    tot = 0
    for pid in pids:
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmHWM:"):
                    tot += int(line.split()[1])
        except OSError:
            pass
    return tot


def bench(binary: Path, cat: str, n: int, threads: int, variant: int = 3, tile: int = 65536,
          sel: int = 1250, repeats: int = 3, pool: Pool | None = None) -> dict:
    own = pool is None
    if own:
        pool = Pool(binary, threads)
    parts = align_parts(n, threads, tile)
    parts = [p for p in parts]
    best = None
    runs = []
    try:
        pool.run(cat, [(0, min(n, tile * 4))] * 1, variant, tile, sel)  # warmup
        for _ in range(repeats):
            replies, wall = pool.run(cat, parts, variant, tile, sel)
            runs.append(wall)
            if best is None or wall < best[0]:
                best = (wall, replies)
        hwm = rss_kb([p.pid for p, _, _ in pool.ws])
    finally:
        if own:
            pool.close()
    wall, replies = best
    count = sum(r["count"] for r in replies)
    s = sum(r["sum"] for r in replies)
    nz = [r for r in replies if r["count"]]
    digest = 0
    idx_xor = 0
    rows_seen = 0
    mismatch = 0
    for r in replies:
        digest ^= r["digest"]
        idx_xor ^= r["idx_xor"]
        rows_seen += r["rows_seen"]
        mismatch += r["mismatch"]
    su = s & ((1 << 128) - 1)
    n_unique = tile if cat == "A" else n
    return {
        "engine": "rattle_verdict_O3_worker",
        "binary": str(binary),
        "category": cat,
        "n_logical": n,
        "n_unique": n_unique,
        "unique_bytes": n_unique * 24 + (n_unique + 7) // 8,
        "threads": threads,
        "worker_processes": threads,
        "variant": variant,
        "tile_rows": tile,
        "sel_threshold": sel,
        "seconds": wall,
        "seconds_all_repeats": runs,
        "repeats": repeats,
        "logical_rows_per_sec": n / wall if wall else 0,
        "worker_wall_ns_max": max(r["wall_ns"] for r in replies),
        "kernel_ns_max_worker": max(r["kernel_ns"] for r in replies),
        "gen_ns_max_worker": max(r["gen_ns"] for r in replies),
        "count": count,
        "sum_i128": str(s),
        "sum_lo": su & ((1 << 64) - 1),
        "sum_hi": su >> 64,
        "min": min(r["min_v"] for r in nz) if nz else None,
        "max": max(r["max_v"] for r in nz) if nz else None,
        "digest": f"{digest:016x}",
        "idx_xor": f"{idx_xor:016x}",
        "rows_seen": rows_seen,
        "partition_ok": rows_seen == n,
        "fold_mismatch_count": mismatch,
        "workers_rss_hwm_kb_sum": hwm,
        "verified_kernel_boundary": "per-tile proved fused filter+project (A/B)" if cat != "C" else "none (Category C is scalar unverified driver code)",
        "unverified_orchestration": "worker driver, generation, accumulator fold, process pool, host merge",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--cat", default="B")
    ap.add_argument("--n", type=int, default=10_000_000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--variant", type=int, default=3)
    ap.add_argument("--tile", type=int, default=65536)
    ap.add_argument("--sel", type=int, default=1250)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    print(json.dumps(bench(Path(a.bin), a.cat.upper(), a.n, a.threads, a.variant, a.tile, a.sel, a.repeats), indent=2))


if __name__ == "__main__":
    main()
