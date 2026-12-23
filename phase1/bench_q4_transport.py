#!/usr/bin/env python3
"""Phase 1 Q4 benchmark: control + data transfer overhead between PyArrow and Rattle."""
import ctypes
import json
import mmap
import os
import random
import statistics
import struct
import subprocess
import time
import pyarrow as pa
import pyarrow.compute as pc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RATTLE_COLUMNAR_OUT", HERE)
SO_PATH = os.environ.get("RATTLE_SO_PATH", os.path.join(OUT, "out_arrow_kernel_so", "libarrow_kernel.so"))
WORKER_BIN = os.environ.get("RATTLE_WORKER_BIN", os.path.join(OUT, "out_verified_worker", "verified_worker"))


def make_dataset(n: int, seed: int = 42):
    """Generate Arrow int64 columns a, b (20% nulls), c quickly."""
    # Generate 4096 random values and tile for fast 8M dataset generation
    rng = random.Random(seed)
    tile = min(n, 4096)
    a_tile = [rng.randint(-500, 500) for _ in range(tile)]
    b_tile = [None if rng.random() < 0.2 else rng.randint(-1000, 1000) for _ in range(tile)]
    c_tile = [rng.randint(0, 1000) for _ in range(tile)]
    if n <= tile:
        a_list, b_list, c_list = a_tile, b_tile, c_tile
    else:
        reps = (n + tile - 1) // tile
        a_list = (a_tile * reps)[:n]
        b_list = (b_tile * reps)[:n]
        c_list = (c_tile * reps)[:n]
    a = pa.array(a_list, type=pa.int64())
    b = pa.array(b_list, type=pa.int64())
    c = pa.array(c_list, type=pa.int64())
    return a, b, c


def stats_us(times_s: list[float]) -> dict:
    us = sorted(t * 1e6 for t in times_s)
    n = len(us)
    p50 = statistics.median(us)
    p95 = us[min(n - 1, int(0.95 * n))]
    return {"min_us": round(us[0], 3), "p50_us": round(p50, 3), "p95_us": round(p95, 3), "iters": n}


def read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("unexpected EOF")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def write_all(fd: int, data: memoryview | bytes):
    mv = memoryview(data)
    off = 0
    total = len(mv)
    while off < total:
        n = os.write(fd, mv[off:])
        off += n


def run_benchmarks():
    lib = ctypes.CDLL(SO_PATH)
    lib.arrow_noop.argtypes = [ctypes.c_size_t]
    lib.arrow_noop.restype = ctypes.c_size_t
    lib.arrow_filter_project_i64.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.arrow_filter_project_i64.restype = ctypes.c_size_t

    results = {"noop": {}, "sizes": {}}

    # =========================================================================
    # 1. Pure control overhead (no-op call, 0 bytes payload)
    # =========================================================================
    # 1a. In-process .so ctypes no-op
    for _ in range(1000):
        lib.arrow_noop(7)
    t_so = []
    for _ in range(20000):
        t0 = time.perf_counter()
        _ = lib.arrow_noop(7)
        t_so.append(time.perf_counter() - t0)
    results["noop"]["inproc_so_ctypes"] = stats_us(t_so)

    # 1b. Persistent verified worker pipe ping (op=0)
    shm_fd = os.memfd_create("rattle_shm")
    os.ftruncate(shm_fd, 4096)
    proc = subprocess.Popen(
        [WORKER_BIN],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        pass_fds=(shm_fd,),
    )
    in_fd = proc.stdin.fileno()
    out_fd = proc.stdout.fileno()
    hdr_noop = struct.pack("<QQ", 0, 42)
    for _ in range(200):
        write_all(in_fd, hdr_noop)
        assert struct.unpack("<Q", read_exact(out_fd, 8))[0] == 42
    t_ping = []
    for _ in range(5000):
        t0 = time.perf_counter()
        write_all(in_fd, hdr_noop)
        _ = read_exact(out_fd, 8)
        t_ping.append(time.perf_counter() - t0)
    results["noop"]["persistent_worker_pipe_ping"] = stats_us(t_ping)
    write_all(in_fd, struct.pack("<QQ", 9, 0))
    proc.wait()
    os.close(shm_fd)

    # 1c. Spawn-per-call no-op (spawn worker, send op=0, op=9, wait)
    t_spawn_noop = []
    payload = struct.pack("<QQ", 0, 42) + struct.pack("<QQ", 9, 0)
    for _ in range(50):
        t0 = time.perf_counter()
        p = subprocess.run([WORKER_BIN], input=payload, capture_output=True, check=True)
        t_spawn_noop.append(time.perf_counter() - t0)
        assert struct.unpack("<Q", p.stdout)[0] == 42
    results["noop"]["spawn_per_call_noop"] = stats_us(t_spawn_noop)

    print("=== NO-OP CONTROL OVERHEAD (microseconds) ===")
    for k, v in results["noop"].items():
        print(f"  {k:32s}: min={v['min_us']:8.3f} us  p50={v['p50_us']:8.3f} us  p95={v['p95_us']:8.3f} us")

    # =========================================================================
    # 2. Data + compute benchmarks across 1K, 128K, 8M rows
    # =========================================================================
    configs = [
        ("1K_rows", 1_000, 2000, 200, 200, 30),
        ("128K_rows", 128_000, 300, 50, 50, 15),
        ("8M_rows", 8_000_000, 20, 10, 10, 5),
    ]

    for label, n, it_so, it_shm, it_pipe, it_spawn in configs:
        print(f"\n=== BENCHMARKING {label} (n={n:,}) ===")
        a, b, c = make_dataset(n)
        a_buf = a.buffers()[1]
        b_valid_buf = b.buffers()[0]
        b_buf = b.buffers()[1]
        c_buf = c.buffers()[1]

        col_bytes = n * 8
        valid_bytes = (n + 7) // 8
        off_a = 0
        off_b = col_bytes
        off_c = col_bytes * 2
        off_v = col_bytes * 3
        off_out = ((off_v + valid_bytes + 63) // 64) * 64
        total_shm = off_out + col_bytes

        # Reference PyArrow compute
        def run_pyarrow():
            cond = pc.and_(pc.and_(pc.greater(a, 100), pc.is_valid(b)), pc.less(c, 500))
            return pc.add(pc.multiply(pc.filter(a, cond), 3), pc.filter(b, cond))

        expected = run_pyarrow()
        n_out = len(expected)
        total_io_bytes = 3 * col_bytes + valid_bytes + n_out * 8

        # Benchmark PyArrow compute
        t_pa = []
        for _ in range(max(5, it_shm)):
            t0 = time.perf_counter()
            _ = run_pyarrow()
            t_pa.append(time.perf_counter() - t0)

        # 2a. In-process .so (0-copy PyArrow buffers)
        out_buf = pa.allocate_buffer(col_bytes, resizable=False)
        written = lib.arrow_filter_project_i64(
            a_buf.address, n, b_buf.address, n, c_buf.address, n,
            b_valid_buf.address, len(b_valid_buf), out_buf.address, n,
        )
        res_so = pa.Array.from_buffers(pa.int64(), written, [None, out_buf])
        assert res_so.equals(expected), "inproc_so mismatch!"

        t_so = []
        for _ in range(it_so):
            t0 = time.perf_counter()
            w = lib.arrow_filter_project_i64(
                a_buf.address, n, b_buf.address, n, c_buf.address, n,
                b_valid_buf.address, len(b_valid_buf), out_buf.address, n,
            )
            _ = pa.Array.from_buffers(pa.int64(), w, [None, out_buf])
            t_so.append(time.perf_counter() - t0)

        # 2b. Persistent verified worker over memfd (op=1)
        shm_fd = os.memfd_create("rattle_shm")
        os.ftruncate(shm_fd, total_shm)
        mm = mmap.mmap(shm_fd, total_shm)
        # Pre-populate Arrow buffers directly into memfd mmap (zero-copy producer layout)
        mm[off_a:off_a + col_bytes] = memoryview(a_buf)
        mm[off_b:off_b + col_bytes] = memoryview(b_buf)
        mm[off_c:off_c + col_bytes] = memoryview(c_buf)
        mm[off_v:off_v + valid_bytes] = memoryview(b_valid_buf)[:valid_bytes]
        mm_mv = memoryview(mm)

        proc = subprocess.Popen(
            [WORKER_BIN],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=(shm_fd,),
            )
        in_fd = proc.stdin.fileno()
        out_fd = proc.stdout.fileno()

        hdr_shm = struct.pack("<QQ", 1 | (shm_fd << 32), n)
        # Warmup + correctness check
        write_all(in_fd, hdr_shm)
        w = struct.unpack("<Q", read_exact(out_fd, 8))[0]
        shm_out_pa = pa.Array.from_buffers(pa.int64(), w, [None, pa.py_buffer(mm_mv[off_out:off_out + w * 8])])
        assert shm_out_pa.equals(expected), "persistent_memfd mismatch!"

        # Measure persistent memfd (when Arrow buffers already live in memfd)
        t_shm = []
        for _ in range(it_shm):
            t0 = time.perf_counter()
            write_all(in_fd, hdr_shm)
            w = struct.unpack("<Q", read_exact(out_fd, 8))[0]
            _ = pa.Array.from_buffers(pa.int64(), w, [None, pa.py_buffer(mm_mv[off_out:off_out + w * 8])])
            t_shm.append(time.perf_counter() - t0)

        # 2c. Persistent verified worker over stdin/stdout pipes (op=2)
        # Note: for 8M rows (193 MB), writing all stdin before reading stdout works because worker reads all inputs before writing output!
        hdr_pipe = struct.pack("<QQ", 2, n)
        a_mv, b_mv, c_mv, v_mv = memoryview(a_buf), memoryview(b_buf), memoryview(c_buf), memoryview(b_valid_buf)[:valid_bytes]
        # Warmup + correctness check
        write_all(in_fd, hdr_pipe)
        write_all(in_fd, a_mv)
        write_all(in_fd, b_mv)
        write_all(in_fd, c_mv)
        write_all(in_fd, v_mv)
        w = struct.unpack("<Q", read_exact(out_fd, 8))[0]
        out_raw = read_exact(out_fd, w * 8)
        pipe_out_pa = pa.Array.from_buffers(pa.int64(), w, [None, pa.py_buffer(out_raw)])
        assert pipe_out_pa.equals(expected), "persistent_pipe mismatch!"

        t_pipe = []
        for _ in range(it_pipe):
            t0 = time.perf_counter()
            write_all(in_fd, hdr_pipe)
            write_all(in_fd, a_mv)
            write_all(in_fd, b_mv)
            write_all(in_fd, c_mv)
            write_all(in_fd, v_mv)
            w = struct.unpack("<Q", read_exact(out_fd, 8))[0]
            out_raw = read_exact(out_fd, w * 8)
            _ = pa.Array.from_buffers(pa.int64(), w, [None, pa.py_buffer(out_raw)])
            t_pipe.append(time.perf_counter() - t0)

        write_all(in_fd, struct.pack("<QQ", 9, 0))
        proc.wait()

        # 2d. Spawn-per-call verified binary over memfd (op=1 + op=9)
        t_spawn = []
        req_spawn = struct.pack("<QQ", 1 | (shm_fd << 32), n) + struct.pack("<QQ", 9, 0)
        for _ in range(it_spawn):
            t0 = time.perf_counter()
            p = subprocess.run(
                [WORKER_BIN],
                input=req_spawn,
                capture_output=True,
                pass_fds=(shm_fd,),
                        check=True,
            )
            w = struct.unpack("<Q", p.stdout)[0]
            _ = pa.Array.from_buffers(pa.int64(), w, [None, pa.py_buffer(mm_mv[off_out:off_out + w * 8])])
            t_spawn.append(time.perf_counter() - t0)

        del shm_out_pa
        _ = None
        import gc; gc.collect()
        mm_mv.release()
        mm.close()
        os.close(shm_fd)

        def summarize(times):
            s = stats_us(times)
            gb_s = (total_io_bytes / 1e9) / (s["p50_us"] * 1e-6)
            s["effective_gb_s"] = round(gb_s, 3)
            return s

        entry = {
            "n_rows": n,
            "n_out": n_out,
            "total_io_bytes": total_io_bytes,
            "inproc_so_0copy": summarize(t_so),
            "persistent_memfd_verdict": summarize(t_shm),
            "persistent_pipe_verdict": summarize(t_pipe),
            "spawn_per_call_memfd_verdict": summarize(t_spawn),
            "pyarrow_compute_ref": summarize(t_pa),
        }
        results["sizes"][label] = entry
        for name in ["inproc_so_0copy", "persistent_memfd_verdict", "persistent_pipe_verdict", "spawn_per_call_memfd_verdict", "pyarrow_compute_ref"]:
            v = entry[name]
            print(f"  {name:30s}: min={v['min_us']:10.2f} us  p50={v['p50_us']:10.2f} us  p95={v['p95_us']:10.2f} us  ({v['effective_gb_s']:6.2f} GB/s)")

    out_json = os.path.join(HERE, "q4_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw results to {out_json}")


if __name__ == "__main__":
    run_benchmarks()
