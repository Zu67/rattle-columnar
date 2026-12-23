#!/usr/bin/env python3
"""F-011 Non-Periodic Random Signed int64 Benchmark across multiple selectivities
(~1%, ~16%, ~50%, ~90%) + tiled control, at 128K and 8M rows.
Compares PyArrow (A), C scalar (B1), C AVX-512 (B2), Rattle .so scalar (D1),
Rattle verdict scalar (D2 compute & e2e), and Rattle verdict AVX-512 (E compute & e2e).
Symmetric output buffer allocation; warmup + min/p50/p95/stdev."""
import ctypes
import json
import os
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
RESULTS = PHASE2 / "results"
WORK = Path(os.environ.get("RATTLE_F010_WORK", "/tmp/rattle-f010-reg"))

GEN_C = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static inline uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Generate non-periodic signed int64 columns with approximate target selectivity.
   a > 100 && c < 500 && b_valid[i].
   sel_mode: 1 (~1%), 16 (~16%), 50 (~50%), 90 (~90%), 0 (tiled ~16% control). */
void gen_dataset(int64_t *a, int64_t *b, int64_t *c, uint8_t *bv, size_t n, int sel_mode, uint64_t seed) {
    size_t bm_bytes = (n + 7) / 8;
    memset(bv, 0, bm_bytes);
    if (sel_mode == 0) {
        /* Tiled 4096-row periodic control (matches original bench_ae.py pattern) */
        for (size_t i = 0; i < n; i++) {
            size_t j = i & 4095;
            a[i] = (int64_t)(((j * 1103515245ULL + 12345ULL) & 511ULL));
            b[i] = (int64_t)(((j * 2654435761ULL) & 65535ULL));
            c[i] = (int64_t)(((j * 214013ULL + 2531011ULL) % 2000ULL));
            if ((j % 5) != 0) bv[i >> 3] |= (uint8_t)(1u << (i & 7));
        }
        return;
    }
    uint64_t s1 = seed ^ 0x1111111111111111ULL;
    uint64_t s2 = seed ^ 0x2222222222222222ULL;
    uint64_t s3 = seed ^ 0x3333333333333333ULL;
    uint64_t s4 = seed ^ 0x4444444444444444ULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t r1 = splitmix64(&s1);
        uint64_t r2 = splitmix64(&s2);
        uint64_t r3 = splitmix64(&s3);
        uint64_t r4 = splitmix64(&s4);
        b[i] = (int64_t)(r2 % 20000ULL) - 10000;
        if (sel_mode == 1) {
            /* P(a>100)=0.1, P(c<500)=0.2, P(valid)=0.5 => ~1.0% */
            a[i] = (int64_t)(r1 % 1000ULL) - 800; /* [-800, 199], >100 is 99/1000 */
            c[i] = (int64_t)(r3 % 1000ULL) + 300; /* [300, 1299], <500 is 200/1000 */
            if ((r4 & 1ULL) != 0) bv[i >> 3] |= (uint8_t)(1u << (i & 7));
        } else if (sel_mode == 16) {
            /* P(a>100)~0.57, P(c<500)=0.35, P(valid)=0.8 => ~16% (with negatives!) */
            a[i] = (int64_t)(r1 % 700ULL) - 200;  /* [-200, 499] */
            c[i] = (int64_t)(r3 % 2000ULL) - 200; /* [-200, 1799] */
            if ((r4 % 5ULL) != 0) bv[i >> 3] |= (uint8_t)(1u << (i & 7));
        } else if (sel_mode == 50) {
            /* P(a>100)~0.8, P(c<500)~0.78, P(valid)=0.8 => ~50% */
            a[i] = (int64_t)(r1 % 1000ULL) - 100; /* [-100, 899] */
            c[i] = (int64_t)(r3 % 1000ULL) - 280; /* [-280, 719] */
            if ((r4 % 5ULL) != 0) bv[i >> 3] |= (uint8_t)(1u << (i & 7));
        } else {
            /* sel_mode == 90: P(a>100)~0.95, P(c<500)~0.98, P(valid)=0.96 => ~90% */
            a[i] = (int64_t)(r1 % 1000ULL) + 51;  /* [51, 1050], >100 is 950/1000 */
            c[i] = (int64_t)(r3 % 1000ULL) - 480; /* [-480, 519], <500 is 980/1000 */
            if ((r4 % 25ULL) != 0) bv[i >> 3] |= (uint8_t)(1u << (i & 7));
        }
    }
}
"""


def summarize_us(us_list):
    s = sorted(us_list)
    return {
        "min_us": round(s[0], 2),
        "p50_us": round(statistics.median(s), 2),
        "p95_us": round(s[int(len(s) * 0.95)], 2),
        "stdev_us": round(statistics.stdev(s), 2) if len(s) > 1 else 0.0,
        "runs": len(s),
    }


def bench(fn, warmup=2, iters=7):
    res = None
    for _ in range(warmup):
        res = fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    return summarize_us(ts), res


def main():
    with tempfile.TemporaryDirectory(prefix="f011_gen_") as td:
        gen_c = Path(td) / "gen.c"
        gen_so = Path(td) / "libgen.so"
        gen_c.write_text(GEN_C)
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(gen_c), "-o", str(gen_so)], check=True)
        glib = ctypes.CDLL(str(gen_so))
        c_vp, c_sz = ctypes.c_void_p, ctypes.c_size_t
        glib.gen_dataset.argtypes = [c_vp, c_vp, c_vp, c_vp, c_sz, ctypes.c_int, ctypes.c_uint64]

        rlib = ctypes.CDLL(str(WORK / "col_lib_so/libcol_lib.so"))
        clib = ctypes.CDLL(str(WORK / "libcol_c.so"))
        rlib.col_fused_filter_project_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]
        rlib.col_fused_filter_project_i64.restype = c_sz
        for fn in (clib.c_fused_scalar, clib.c_fused_avx512):
            fn.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_sz]
            fn.restype = c_sz

        worker_bin = str(WORK / "avx512_col_worker/avx512_col_worker")
        memfd = os.memfd_create("f011_bench")
        os.set_inheritable(memfd, True)
        proc = subprocess.Popen([worker_bin], stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(memfd,))

        def wcall(op: int, arg2: int, n_rows: int):
            proc.stdin.write(struct.pack("<QQ", (arg2 << 32) | op, n_rows))
            proc.stdin.flush()
            return struct.unpack("<Q", proc.stdout.read(8))[0]

        report = {"seed": 42, "runs": {}}
        try:
            for n_label, n, iters in [("128K", 131072, 9), ("8M", 8388608, 7)]:
                bm_bytes = (n + 7) // 8
                a_buf = pa.allocate_buffer(n * 8)
                b_buf = pa.allocate_buffer(n * 8)
                c_buf = pa.allocate_buffer(n * 8)
                bv_buf = pa.allocate_buffer(bm_bytes)
                out_b1 = pa.allocate_buffer(n * 8)
                out_b2 = pa.allocate_buffer(n * 8)
                out_d1 = pa.allocate_buffer(n * 8)

                report["runs"][n_label] = {}
                for sel_label, sel_mode in [
                    ("tiled_16pct", 0),
                    ("rand_1pct", 1),
                    ("rand_16pct", 16),
                    ("rand_50pct", 50),
                    ("rand_90pct", 90),
                ]:
                    glib.gen_dataset(a_buf.address, b_buf.address, c_buf.address, bv_buf.address, n, sel_mode, 42)
                    pa_a = pa.Array.from_buffers(pa.int64(), n, [None, a_buf])
                    pa_b = pa.Array.from_buffers(pa.int64(), n, [bv_buf, b_buf])
                    pa_c = pa.Array.from_buffers(pa.int64(), n, [None, c_buf])

                    def run_pa():
                        m = pc.and_(pc.and_(pc.greater(pa_a, 100), pc.is_valid(pa_b)), pc.less(pa_c, 500))
                        return pc.add(pc.multiply(pc.filter(pa_a, m), 3), pc.filter(pa_b, m))

                    t_pa, pa_res = bench(run_pa, warmup=1, iters=iters)
                    ref_cnt = len(pa_res)
                    ref_bytes = bytes(pa_res.buffers()[1])[:ref_cnt * 8]

                    t_b1, cnt_b1 = bench(lambda: clib.c_fused_scalar(a_buf.address, b_buf.address, c_buf.address, bv_buf.address, out_b1.address, n), warmup=2, iters=iters)
                    t_b2, cnt_b2 = bench(lambda: clib.c_fused_avx512(a_buf.address, b_buf.address, c_buf.address, bv_buf.address, out_b2.address, n), warmup=2, iters=iters)
                    t_d1, cnt_d1 = bench(lambda: rlib.col_fused_filter_project_i64(a_buf.address, n, b_buf.address, n, c_buf.address, n, bv_buf.address, bm_bytes, out_d1.address, n), warmup=2, iters=iters)
                    assert cnt_b1 == ref_cnt and bytes(out_b1)[:cnt_b1 * 8] == ref_bytes
                    assert cnt_b2 == ref_cnt and bytes(out_b2)[:cnt_b2 * 8] == ref_bytes
                    assert cnt_d1 == ref_cnt and bytes(out_d1)[:cnt_d1 * 8] == ref_bytes

                    # Load into memfd for D2 and E
                    col_bytes = n * 8
                    os.ftruncate(memfd, col_bytes * 4 + bm_bytes)
                    os.pwrite(memfd, memoryview(a_buf), 0)
                    os.pwrite(memfd, memoryview(b_buf), col_bytes)
                    os.pwrite(memfd, memoryview(c_buf), col_bytes * 2)
                    os.pwrite(memfd, memoryview(bv_buf), col_bytes * 3)

                    cnt_d2 = wcall(1, memfd, n)
                    assert cnt_d2 == ref_cnt and os.pread(memfd, cnt_d2 * 8, col_bytes * 3 + bm_bytes) == ref_bytes
                    cnt_e = wcall(2, memfd, n)
                    assert cnt_e == ref_cnt and os.pread(memfd, cnt_e * 8, col_bytes * 3 + bm_bytes) == ref_bytes

                    t_d2_c, _ = bench(lambda: wcall(11, 1, n), warmup=2, iters=iters)
                    t_e_c, _ = bench(lambda: wcall(12, 1, n), warmup=2, iters=iters)
                    t_e_e2e, _ = bench(lambda: wcall(2, memfd, n), warmup=1, iters=min(iters, 5))

                    entry = {
                        "rows": n,
                        "matched": ref_cnt,
                        "actual_sel_pct": round(100.0 * ref_cnt / n, 2),
                        "A_pyarrow": t_pa,
                        "B1_c_scalar": t_b1,
                        "B2_c_avx512": t_b2,
                        "D1_rattle_so_scalar": t_d1,
                        "D2_rattle_verdict_scalar_compute": t_d2_c,
                        "E_rattle_verdict_avx512_compute": t_e_c,
                        "E_rattle_verdict_avx512_e2e": t_e_e2e,
                    }
                    report["runs"][n_label][sel_label] = entry
                    print(
                        f"{n_label:4s} {sel_label:12s} (sel={entry['actual_sel_pct']:5.2f}%) | "
                        f"PA={t_pa['p50_us']:8.1f} | B1={t_b1['p50_us']:8.1f} | B2={t_b2['p50_us']:8.1f} | "
                        f"D1={t_d1['p50_us']:8.1f} | D2c={t_d2_c['p50_us']:8.1f} | Ec={t_e_c['p50_us']:8.1f} | Ee2e={t_e_e2e['p50_us']:8.1f} us"
                    )
        finally:
            proc.stdin.close()
            proc.wait()
            os.close(memfd)

    out_path = RESULTS / "bench_f011_nonperiodic.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
