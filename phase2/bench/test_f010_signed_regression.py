#!/usr/bin/env python3
"""F-010 Regression Test: signed int64 comparisons & wrapping projection across
Python reference, C scalar (B1), C AVX-512 (B2), Rattle .so (D1),
Rattle verdict scalar (D2), and Rattle verdict AVX-512 (E)."""
import ctypes
import json
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
sys.path.insert(0, str(PHASE2))
import rattle_driver as d  # noqa: E402

PROC = "x86-64-v4+vbmi2+vnni+vpopcntdq"
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


def wrap64(x: int) -> int:
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x


def ref_filter_project(a, b, c, bm):
    out = []
    for i in range(len(a)):
        if a[i] > 100 and c[i] < 500 and ((bm[i >> 3] >> (i & 7)) & 1):
            out.append(wrap64(wrap64(a[i] * 3) + b[i]))
    return out


class WorkerClient:
    def __init__(self, binary_path: str):
        self.fd = os.memfd_create("f010_test", 0)
        os.set_inheritable(self.fd, True)
        self.proc = subprocess.Popen(
            [binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=(self.fd,),
        )

    def run(self, op: int, a, b, c, bm):
        n = len(a)
        col_bytes = n * 8
        bm_bytes = (n + 7) // 8
        payload = (
            struct.pack(f"<{n}q", *a)
            + struct.pack(f"<{n}q", *b)
            + struct.pack(f"<{n}q", *c)
            + bytes(bm)
        )
        os.ftruncate(self.fd, len(payload) + col_bytes)
        os.pwrite(self.fd, payload, 0)
        op_raw = (op & 0xFFFFFFFF) | ((self.fd & 0xFFFFFFFF) << 32)
        self.proc.stdin.write(struct.pack("<QQ", op_raw, n))
        self.proc.stdin.flush()
        resp = self.proc.stdout.read(8)
        assert len(resp) == 8, f"worker closed unexpectedly on op={op}, n={n}"
        (written,) = struct.unpack("<Q", resp)
        if written == 0:
            return []
        raw_out = os.pread(self.fd, written * 8, col_bytes * 3 + bm_bytes)
        return list(struct.unpack(f"<{written}q", raw_out))

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        finally:
            os.close(self.fd)


def make_bm(bits):
    bm = bytearray((len(bits) + 7) // 8)
    for i, v in enumerate(bits):
        if v:
            bm[i >> 3] |= 1 << (i & 7)
    return bm


def main():
    work = Path(os.environ.get("RATTLE_F010_WORK", "/tmp/rattle-f010-reg"))
    work.mkdir(parents=True, exist_ok=True)

    # 1. Verify & build avx512_col_worker (D2 + E)
    w_res = d.verify_and_build_binary(
        "avx512_col_worker",
        str(HERE / "avx512_col_worker/main.rt"),
        str(work / "avx512_col_worker"),
        specs=[("Lib.antt", str(HERE / "avx512_col_worker/specs_lib.antt"))],
        proofs=[
            ("Invariants.antt", str(HERE / "avx512_col_worker/invariants.antt")),
            ("PredTile.antt", str(HERE / "avx512_col_worker/proof_pred_tile.antt")),
            ("Lib.antt", str(HERE / "avx512_col_worker/proof_lib.antt")),
        ],
        processor=PROC,
        o3=True,
    )
    print("avx512_col_worker verdict -O3 OK:", json.dumps(w_res["timings"]))

    # Confirm vpcmpltq (signed) and zero vpcmpltuq (unsigned) in ELF
    od = subprocess.check_output(["objdump", "-d", w_res["binary"]], text=True)
    assert "vpcmpltq" in od, "Expected signed vpcmpltq in avx512_col_worker ELF"
    assert "vpcmpltuq" not in od, "Found unsigned vpcmpltuq in avx512_col_worker ELF!"
    print("objdump check PASSED: vpcmpltq present, vpcmpltuq absent")

    # 2. Verify & build avx512_worker smoke test
    sw_res = d.verify_and_build_binary(
        "avx512_worker",
        str(HERE / "avx512_worker/main.rt"),
        str(work / "avx512_worker"),
        specs=[("Lib.antt", str(HERE / "avx512_worker/specs_lib.antt"))],
        proofs=[
            ("Invariants.antt", str(HERE / "avx512_worker/invariants.antt")),
            ("PredTile.antt", str(HERE / "avx512_worker/proof_pred_tile.antt")),
            ("Lib.antt", str(HERE / "avx512_worker/proof_lib.antt")),
        ],
        processor=PROC,
        o3=True,
    )
    rc = subprocess.run([sw_res["binary"]], check=False).returncode
    assert rc == 0, f"avx512_worker smoke test exited with {rc}"
    print("avx512_worker verdict -O3 + run OK:", json.dumps(sw_res["timings"]))

    # 3. Build libcol_lib.so (D1) and libcol_c.so (B1/B2)
    so_res = d.build_shared_object(
        "col_lib", str(PHASE2 / "primitives/col_lib.rt"), str(work / "col_lib_so"), o3=True
    )
    c_so = str(work / "libcol_c.so")
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", c_so, str(HERE / "col_c.c")],
        check=True,
    )

    rlib = ctypes.CDLL(so_res["so"])
    clib = ctypes.CDLL(c_so)
    c_vp, c_sz = ctypes.c_void_p, ctypes.c_size_t
    rlib.col_fused_filter_project_i64.argtypes = [c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz]
    rlib.col_fused_filter_project_i64.restype = c_sz
    for fn in (clib.c_fused_scalar, clib.c_fused_avx512):
        fn.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_sz]
        fn.restype = c_sz

    worker = WorkerClient(w_res["binary"])
    try:
        # Case A: Explicit signed edge cases
        edge_rows = [
            # (a, b, c, valid, expected_keep)
            (-5, 1, 0, True, False),             # F-010 canonical negative a -> drop
            (101, 1, -1, True, True),            # F-010 canonical negative c -> keep (304)
            (INT64_MIN, 0, 0, True, False),      # INT64_MIN a -> drop
            (INT64_MAX, 7, INT64_MIN, True, True),  # INT64_MAX a, INT64_MIN c -> keep (wrapping)
            (101, INT64_MIN, INT64_MIN, True, True),
            (101, INT64_MAX, 499, True, True),
            (100, 1, 499, True, False),          # threshold a == 100 -> drop
            (101, 1, 500, True, False),          # threshold c == 500 -> drop
            (-1, 5, -1, True, False),            # both -1 -> drop
            (0, 5, 0, True, False),              # both 0 -> drop
            (200, 10, -50, False, False),        # null validity bit -> drop
            (200, -100, 0, True, True),          # valid negative b -> keep (500)
        ]
        # Repeat inside a 2048-row tile AND standalone to hit BOTH AVX-512 tile and tail paths
        cases = [("explicit_12_rows", edge_rows)]

        # Partial SIMD tile lengths: 1, 7, 8, 9, 63, 64, 65, 2047, 2048, 2049, 4097
        rng = random.Random(20261220)
        for length in [1, 7, 8, 9, 63, 64, 65, 2047, 2048, 2049, 4097]:
            rows = []
            for idx in range(length):
                if idx < len(edge_rows):
                    rows.append(edge_rows[idx])
                else:
                    choice = idx % 7
                    if choice == 0:
                        a_v = rng.randint(-1000, 1000)
                        c_v = rng.randint(-1000, 1000)
                    elif choice == 1:
                        a_v = INT64_MIN
                        c_v = INT64_MIN
                    elif choice == 2:
                        a_v = INT64_MAX
                        c_v = 499
                    elif choice == 3:
                        a_v = 100
                        c_v = 499
                    elif choice == 4:
                        a_v = 101
                        c_v = 500
                    else:
                        a_v = rng.randint(-50, 300)
                        c_v = rng.randint(-50, 700)
                    b_v = rng.randint(-10000, 10000)
                    v_b = (rng.randint(0, 3) != 0)
                    rows.append((a_v, b_v, c_v, v_b, None))
            cases.append((f"len_{length}", rows))

        for name, rows in cases:
            n = len(rows)
            a = [r[0] for r in rows]
            b = [r[1] for r in rows]
            c = [r[2] for r in rows]
            bm = make_bm([r[3] for r in rows])

            exp = ref_filter_project(a, b, c, bm)
            if name == "explicit_12_rows":
                assert exp[0] == 304, f"Expected first kept output 304, got {exp}"

            a_arr = (ctypes.c_int64 * n)(*a)
            b_arr = (ctypes.c_int64 * n)(*b)
            c_arr = (ctypes.c_int64 * n)(*c)
            bm_arr = (ctypes.c_uint8 * len(bm))(*bm)
            out_arr = (ctypes.c_int64 * n)()

            cnt_b1 = clib.c_fused_scalar(a_arr, b_arr, c_arr, bm_arr, out_arr, n)
            got_b1 = [out_arr[i] for i in range(cnt_b1)]

            cnt_b2 = clib.c_fused_avx512(a_arr, b_arr, c_arr, bm_arr, out_arr, n)
            got_b2 = [out_arr[i] for i in range(cnt_b2)]

            cnt_d1 = rlib.col_fused_filter_project_i64(a_arr, n, b_arr, n, c_arr, n, bm_arr, len(bm), out_arr, n)
            got_d1 = [out_arr[i] for i in range(cnt_d1)]

            got_d2 = worker.run(1, a, b, c, bm)
            got_e = worker.run(2, a, b, c, bm)

            assert got_b1 == exp, f"{name}: B1 mismatch"
            assert got_b2 == exp, f"{name}: B2 mismatch"
            assert got_d1 == exp, f"{name}: D1 mismatch"
            assert got_d2 == exp, f"{name}: D2 mismatch"
            assert got_e == exp, f"{name}: E mismatch"
        print(f"ALL {len(cases)} signed int64 regression cases PASSED identically across Ref, B1, B2, D1, D2, E!")
    finally:
        worker.close()


if __name__ == "__main__":
    main()
