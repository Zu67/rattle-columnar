#!/usr/bin/env python3
"""Verify col_lib (contracts + theorem + typing), run rattle verdict -O3 on
fused_verdict_check.rt, build libcol_lib.so + ctypes edge-case test, and
optionally run 5 negative mutation checks (--mutations)."""
import argparse
import ctypes
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
sys.path.insert(0, str(PHASE2))
import rattle_driver as d  # noqa: E402


def run_ctypes_test(so_path: str) -> None:
    lib = ctypes.CDLL(so_path)
    c_vp, c_sz = ctypes.c_void_p, ctypes.c_size_t
    lib.col_fused_filter_project_i64.argtypes = [
        c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, c_vp, c_sz
    ]
    lib.col_fused_filter_project_i64.restype = c_sz

    def wrap64(x: int) -> int:
        x &= (1 << 64) - 1
        return x - (1 << 64) if x >= (1 << 63) else x

    INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1
    a_list = [INT64_MIN, -500, 0, 100, 101, 101, 200, INT64_MAX, 1000, 101]
    b_list = [1, 2, 3, 4, 5, 6, -100, 7, INT64_MAX, INT64_MIN]
    c_list = [-100, 0, 100, 499, 499, 500, INT64_MIN, 499, -1, 0]
    valid_bits = [True, True, True, True, True, True, True, True, False, True]

    n = len(a_list)
    bm_len = (n + 7) // 8
    bm = bytearray(bm_len)
    for i, v in enumerate(valid_bits):
        if v:
            bm[i >> 3] |= (1 << (i & 7))

    a_arr = (ctypes.c_int64 * n)(*a_list)
    b_arr = (ctypes.c_int64 * n)(*b_list)
    c_arr = (ctypes.c_int64 * n)(*c_list)
    bm_arr = (ctypes.c_uint8 * bm_len)(*bm)
    out_arr = (ctypes.c_int64 * n)()

    cnt = lib.col_fused_filter_project_i64(
        a_arr, n, b_arr, n, c_arr, n, bm_arr, bm_len, out_arr, n
    )
    got = [out_arr[i] for i in range(cnt)]
    expected = [
        wrap64(wrap64(a_list[i] * 3) + b_list[i])
        for i in range(n)
        if a_list[i] > 100 and c_list[i] < 500 and valid_bits[i]
    ]
    assert got == expected, f"ctypes mismatch: got={got}, expected={expected}"
    print(f"ctypes edge-case test PASSED (count={cnt}, values={got})")


def run_mutations() -> None:
    rt_text = (HERE / "col_lib.rt").read_text()
    inv_text = (HERE / "col_lib_invariants.antt").read_text()
    prf_text = (HERE / "proofs_lib.antt").read_text()
    spec_path = str(HERE / "specs_lib.antt")

    fn_idx = rt_text.index('pub extern "C" fn col_fused_filter_project_i64')
    body_start = rt_text.index("{\n    let n = a.len();", fn_idx)
    mut1_rt = rt_text[:body_start] + "{\n    0\n}\n"
    mut1_inv = inv_text[:inv_text.index("abbrev pub col_fused_filter_project_i64")]
    mut1_prf = prf_text.replace(",\n    col_fused_filter_project_i64-loop-i-preserved-goal", "")
    mut1_prf = mut1_prf[:mut1_prf.index("pub col_fused_filter_project_i64-loop-i-preserved")]

    cases = [
        ("mut1_return_0_stub", mut1_rt, mut1_inv, mut1_prf),
        ("mut2_drop_ci_pred", rt_text.replace("if ai > 100 && ci < 500", "if ai > 100"), inv_text, prf_text),
        ("mut3_zero_proj", rt_text.replace("ai.wrapping_mul(3).wrapping_add(bi)", "0"), inv_text, prf_text),
        ("mut4_drop_b_valid", rt_text.replace("bitmap_is_valid(b_valid, i)", "true"), inv_text, prf_text),
        ("mut5_wrong_mul2", rt_text.replace("ai.wrapping_mul(3).wrapping_add(bi)", "ai.wrapping_mul(2).wrapping_add(bi)"), inv_text, prf_text),
    ]

    with tempfile.TemporaryDirectory(prefix="col_lib_mut_") as td:
        for name, m_rt, m_inv, m_prf in cases:
            mdir = Path(td) / name
            mdir.mkdir()
            (mdir / "col_lib.rt").write_text(m_rt)
            (mdir / "inv.antt").write_text(m_inv)
            (mdir / "prf.antt").write_text(m_prf)
            t0 = time.time()
            try:
                d.verify_library(
                    "col_lib",
                    str(mdir / "col_lib.rt"),
                    str(mdir / "out"),
                    specs=[("Lib.antt", spec_path)],
                    proofs=[("Invariants.antt", str(mdir / "inv.antt")), ("Lib.antt", str(mdir / "prf.antt"))],
                )
                raise AssertionError(f"Mutation {name} UNEXPECTEDLY PASSED verification!")
            except RuntimeError as e:
                dt = time.time() - t0
                first_goal = next((l.strip() for l in str(e).splitlines() if "goal " in l or "error:" in l), "rejected")
                print(f"MUTATION {name}: REJECTED ({dt:.2f}s) -- {first_goal}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/tmp/rattle-col-lib-verify")
    ap.add_argument("--mutations", action="store_true")
    args = ap.parse_args()

    work = Path(args.work_dir)
    lib = d.verify_library(
        "col_lib",
        str(HERE / "col_lib.rt"),
        str(work / "col_lib_verify"),
        specs=[("Lib.antt", str(HERE / "specs_lib.antt"))],
        proofs=[
            ("Invariants.antt", str(HERE / "col_lib_invariants.antt")),
            ("Lib.antt", str(HERE / "proofs_lib.antt")),
        ],
    )
    print("col_lib verify_library OK:", json.dumps(lib["timings"]))

    ver = d.verify_and_build_binary(
        "fused_verdict_check",
        str(HERE / "fused_verdict_check.rt"),
        str(work / "fused_verdict_check"),
        deps=[lib],
        proofs=[("Lib.antt", str(HERE / "proofs_lib_min.antt"))],
        o3=True,
    )
    print("fused_verdict_check verdict -O3 OK:", json.dumps(ver["timings"]))
    rc = subprocess.run([ver["binary"]], check=False).returncode
    assert rc == 0, f"fused_verdict_check exited with {rc}"
    print("fused_verdict_check execution OK (exit code 0)")

    so = d.build_shared_object("col_lib", str(HERE / "col_lib.rt"), str(work / "col_lib_so"), o3=True)
    print("build_shared_object OK:", json.dumps(so["timings"]))
    run_ctypes_test(so["so"])

    if args.mutations:
        run_mutations()


if __name__ == "__main__":
    main()
