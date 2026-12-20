#!/usr/bin/env python3
"""Pass 2A Verification, Adversarial Regression, and Negative Mutation Gate.

Verifies phase3/superopt_worker with rattle theorem + rattle verdict -O3, checks ELF
disassembly (vpcmpltq + vpcmpgtq + vmovmskpd present, vpcmpltuq absent), tests all 6
Level-5 verified ops (Scalar, AVX2, AVX-512, Dispatch, Direct Dict, Direct RLE)
bit-for-bit against decoded Python references across signed/edge/null/partial-tile
inputs, validates phase3/templates/emitter.py, and (with --mutations) confirms
rattle theorem rejects 6 targeted negative mutations.
"""
import argparse
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PHASE2 = REPO / "phase2"
WORKER_DIR = HERE / "superopt_worker"
sys.path.insert(0, str(PHASE2))
sys.path.insert(0, str(REPO))
import rattle_driver as d  # noqa: E402
from phase3.templates.emitter import TEMPLATES, emit_pred_tile_avx2, emit_pred_tile_avx512, select_variant  # noqa: E402

PROC = "x86-64-v4+vbmi2+vnni+vpopcntdq"
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
ERR_RESP = 0xFFFF_FFFF_FFFF_FFFF


def wrap64(x: int) -> int:
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x


def ref_filter_project(a, b, c, bm):
    out = []
    for i in range(len(a)):
        if a[i] > 100 and c[i] < 500 and ((bm[i >> 3] >> (i & 7)) & 1):
            out.append(wrap64(wrap64(a[i] * 3) + b[i]))
    return out


def make_bm(bits):
    bm = bytearray((len(bits) + 7) // 8)
    for i, v in enumerate(bits):
        if v:
            bm[i >> 3] |= 1 << (i & 7)
    return bm


class SuperoptClient:
    def __init__(self, binary_path: str):
        self.fd = os.memfd_create("p2a_test", 0)
        os.set_inheritable(self.fd, True)
        self.proc = subprocess.Popen(
            [binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=(self.fd,),
        )

    def _call(self, op: int, n: int, aux: int = 0) -> int:
        op_fd = (op & 0xFFFF_FFFF) | ((self.fd & 0xFFFF_FFFF) << 32)
        self.proc.stdin.write(struct.pack("<QQQ", op_fd, n, aux))
        self.proc.stdin.flush()
        resp = self.proc.stdout.read(8)
        assert len(resp) == 8, f"worker closed unexpectedly on op={op}, n={n}, aux={aux}"
        return struct.unpack("<Q", resp)[0]

    def run_uncomp(self, op: int, a, b, c, bm, aux: int = 0):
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
        written = self._call(op, n, aux)
        assert written != ERR_RESP, f"op={op} returned error"
        if written == 0:
            return []
        raw_out = os.pread(self.fd, written * 8, col_bytes * 3 + bm_bytes)
        return list(struct.unpack(f"<{written}q", raw_out))

    def run_dict(self, dict_a, codes_a, b, c, bm, expect_err: bool = False, op: int = 5):
        n = len(codes_a)
        dlen = len(dict_a)
        col_bytes = n * 8
        bm_bytes = (n + 7) // 8
        payload = (
            struct.pack(f"<{dlen}q", *dict_a)
            + struct.pack(f"<{n}I", *codes_a)
            + struct.pack(f"<{n}q", *b)
            + struct.pack(f"<{n}q", *c)
            + bytes(bm)
        )
        out_off = len(payload)
        os.ftruncate(self.fd, out_off + col_bytes)
        os.pwrite(self.fd, payload, 0)
        written = self._call(op, n, dlen)
        if expect_err:
            assert written == ERR_RESP, f"Expected error for invalid dict codes, got {written}"
            return None
        assert written != ERR_RESP, "dict op returned unexpected error"
        if written == 0:
            return []
        raw_out = os.pread(self.fd, written * 8, out_off)
        return list(struct.unpack(f"<{written}q", raw_out))

    def run_rle(self, run_vals, run_lens, b, c, bm, n_override=None, expect_err: bool = False, op: int = 6):
        n_runs = len(run_vals)
        n = sum(run_lens) if n_override is None else n_override
        col_bytes = n * 8
        bm_bytes = (n + 7) // 8
        payload = (
            struct.pack(f"<{n_runs}q", *run_vals)
            + struct.pack(f"<{n_runs}I", *run_lens)
            + struct.pack(f"<{n}q", *b)
            + struct.pack(f"<{n}q", *c)
            + bytes(bm)
        )
        out_off = len(payload)
        os.ftruncate(self.fd, out_off + col_bytes)
        os.pwrite(self.fd, payload, 0)
        written = self._call(op, n, n_runs)
        if expect_err:
            assert written == ERR_RESP, f"Expected error for invalid RLE lengths, got {written}"
            return None
        assert written != ERR_RESP, "rle op returned unexpected error"
        if written == 0:
            return []
        raw_out = os.pread(self.fd, written * 8, out_off)
        return list(struct.unpack(f"<{written}q", raw_out))

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        finally:
            os.close(self.fd)


def run_mutations():
    rt_orig = (WORKER_DIR / "main.rt").read_text()
    inv_orig = (WORKER_DIR / "invariants.antt").read_text()
    prf_orig = (WORKER_DIR / "proof_lib.antt").read_text()
    spec_path = str(WORKER_DIR / "specs_lib.antt")
    p512_path = str(WORKER_DIR / "proof_pred_tile_avx512.antt")
    p256_path = str(WORKER_DIR / "proof_pred_tile_avx2.antt")

    m1_rt = rt_orig.replace("if ai > 100 && ci < 500", "if ai >= 100 && ci < 500", 1)
    assert m1_rt != rt_orig

    m2_rt = rt_orig.replace(
        "ai.wrapping_mul(3).wrapping_add(bi)",
        "ai.wrapping_mul(3).wrapping_add(bi).wrapping_add(1)",
        1,
    )
    assert m2_rt != rt_orig

    m3_rt = rt_orig.replace(
        "out[written] = fused_row_project(a[row_base + k], b[row_base + k]);",
        "out[written] = fused_row_project(a[row_base + k], b[row_base + k]).wrapping_add(1);",
        1,
    )
    assert m3_rt != rt_orig

    # Mutant 4: return 0 stub on fused_avx2_i64
    a2_s = rt_orig.index("fn fused_avx2_i64(")
    a2_b = rt_orig.index("{\n    let mut mask_tile = [0u8; 256];", a2_s)
    a2_e = rt_orig.index("\n}\n", a2_b) + 3
    m4_rt = rt_orig[:a2_b] + "{\n    0\n}\n" + rt_orig[a2_e:]
    m4_inv = inv_orig.replace("fused_avx2_i64-given, ", "")
    i4_s = m4_inv.index("abbrev pub fused_avx2_i64")
    i4_e = m4_inv.index("abbrev pub fused_avx512_i64")
    m4_inv = m4_inv[:i4_s] + m4_inv[i4_e:]
    p4_s = prf_orig.index("pub fused_avx2_i64-compact_mask_byte-written-requires")
    p4_e = prf_orig.index("pub fused_avx512_i64-compact_mask_byte-written-requires")
    m4_prf = prf_orig[:p4_s] + prf_orig[p4_e:]

    # Mutant 5: corrupted write in dict_filter_project_i64
    m5_rt = rt_orig.replace(
        "out[written] = fused_row_project(dict_a[code], b[i]);",
        "out[written] = 0;",
        1,
    )
    assert m5_rt != rt_orig

    # Mutant 6: wrong run predicate in rle_filter_project_i64 (skips val == 101 passing runs)
    m6_rt = rt_orig.replace(
        "if val > 100 {\n            let val3 = val.wrapping_mul(3);",
        "if val > 101 {\n            let val3 = val.wrapping_mul(3);",
        1,
    )
    assert m6_rt != rt_orig

    cases = [
        ("mut1_pred_ge_100", m1_rt, inv_orig, prf_orig),
        ("mut2_proj_plus_1", m2_rt, inv_orig, prf_orig),
        ("mut3_compact_proj_plus_1", m3_rt, inv_orig, prf_orig),
        ("mut4_avx2_return_0_stub", m4_rt, m4_inv, m4_prf),
        ("mut5_dict_zero_write", m5_rt, inv_orig, prf_orig),
        ("mut6_rle_skip_passing_run", m6_rt, inv_orig, prf_orig),
    ]

    with tempfile.TemporaryDirectory(prefix="p2a_mut_") as td:
        for name, m_rt, m_inv, m_prf in cases:
            md = Path(td) / name
            md.mkdir()
            (md / "main.rt").write_text(m_rt)
            (md / "inv.antt").write_text(m_inv)
            (md / "prf.antt").write_text(m_prf)
            t0 = time.time()
            try:
                d.verify_and_build_binary(
                    "superopt_worker",
                    str(md / "main.rt"),
                    str(md / "out"),
                    specs=[("Lib.antt", spec_path)],
                    proofs=[
                        ("Invariants.antt", str(md / "inv.antt")),
                        ("PredTileAvx512.antt", p512_path),
                        ("PredTileAvx2.antt", p256_path),
                        ("Lib.antt", str(md / "prf.antt")),
                    ],
                    processor=PROC,
                    o3=True,
                )
                raise AssertionError(f"Mutation {name} UNEXPECTEDLY PASSED!")
            except RuntimeError as e:
                assert "theorem" in str(e), f"Expected rattle theorem rejection for {name}, got: {e}"
                print(f"PASS (rejected by rattle theorem): {name:28s} ({time.time() - t0:.2f}s)")
    print("ALL 6 Pass 2A Level-5 negative mutations REJECTED by rattle theorem!")


def main():
    ap = argparse.ArgumentParser(description="Pass 2A verification, regression, and mutation gate")
    ap.add_argument("--mutations", action="store_true", help="Also run all 6 negative mutation checks")
    args = ap.parse_args()

    # 1. Smoke-test Architecture B template emitter
    assert "avx512_pred_tile" in TEMPLATES and "avx2_pred_tile" in TEMPLATES
    em512 = emit_pred_tile_avx512("spark_q1", a_lo=250, c_hi=1000)
    em256 = emit_pred_tile_avx2("spark_q1", a_lo=250, c_hi=1000)
    assert "mov rax (imm 250)," in em512["rt"] and "Rattle.spark_q1." in em512["proof"]
    assert "mov rax (imm 1000)," in em256["rt"] and "vpcmpgtq" in em256["rt"]
    assert select_variant(512) == 1 and select_variant(4096, True, True) == 3 and select_variant(4096, False, True) == 2
    print("Template emitter check PASSED (AVX-512 + AVX2 parameterized emission + variant selector)")

    # 2. Verify & build superopt_worker via rattle verdict -O3
    work = HERE / "work" / "superopt_worker"
    res = d.verify_and_build_binary(
        "superopt_worker",
        str(WORKER_DIR / "main.rt"),
        str(work),
        specs=[("Lib.antt", str(WORKER_DIR / "specs_lib.antt"))],
        proofs=[
            ("Invariants.antt", str(WORKER_DIR / "invariants.antt")),
            ("PredTileAvx512.antt", str(WORKER_DIR / "proof_pred_tile_avx512.antt")),
            ("PredTileAvx2.antt", str(WORKER_DIR / "proof_pred_tile_avx2.antt")),
            ("Lib.antt", str(WORKER_DIR / "proof_lib.antt")),
        ],
        processor=PROC,
        o3=True,
    )
    print("superopt_worker verdict -O3 OK:", json.dumps(res["timings"]))

    # 3. Disassembly check
    od = subprocess.check_output(["objdump", "-d", res["binary"]], text=True)
    assert "vpcmpltq" in od, "Expected signed vpcmpltq (AVX-512)"
    assert "vpcmpgtq" in od and "vmovmskpd" in od, "Expected signed vpcmpgtq + vmovmskpd (AVX2)"
    assert "vpcmpltuq" not in od, "Found unsigned vpcmpltuq!"
    print("objdump check PASSED: vpcmpltq + vpcmpgtq + vmovmskpd present, vpcmpltuq absent")

    # 4. Adversarial functional tests across all 6 verified ops
    edge_rows = [
        (-5, 1, 0, True),
        (101, 1, -1, True),
        (INT64_MIN, 0, 0, True),
        (INT64_MAX, 7, INT64_MIN, True),
        (101, INT64_MIN, INT64_MIN, True),
        (101, INT64_MAX, 499, True),
        (100, 1, 499, True),
        (101, 1, 500, True),
        (-1, 5, -1, True),
        (0, 5, 0, True),
        (200, 10, -50, False),
        (200, -100, 0, True),
    ]

    rng = random.Random(20261220)
    client = SuperoptClient(res["binary"])
    try:
        # 4a. Uncompressed variants: Scalar (1), AVX2 (2), AVX-512 (3), Dispatch (4: auto/1/2/3)
        for length in [1, 7, 8, 63, 2047, 2048, 2049, 4097]:
            rows = []
            for idx in range(length):
                if idx < len(edge_rows):
                    rows.append(edge_rows[idx])
                else:
                    rows.append((rng.randint(-200, 500), rng.randint(-10000, 10000), rng.randint(-200, 1200), rng.randint(0, 3) != 0))
            a = [r[0] for r in rows]
            b = [r[1] for r in rows]
            c = [r[2] for r in rows]
            bm = make_bm([r[3] for r in rows])
            exp = ref_filter_project(a, b, c, bm)
            assert client.run_uncomp(1, a, b, c, bm) == exp, f"Scalar mismatch at len={length}"
            assert client.run_uncomp(2, a, b, c, bm) == exp, f"AVX2 mismatch at len={length}"
            assert client.run_uncomp(3, a, b, c, bm) == exp, f"AVX-512 mismatch at len={length}"
            for var in (0, 1, 2, 3):
                assert client.run_uncomp(4, a, b, c, bm, aux=var) == exp, f"Dispatch(var={var}) mismatch at len={length}"
        print("Uncompressed multi-variant tests PASSED (Scalar, AVX2, AVX-512, Dispatch across 8 lengths)")

        # 4b. Direct Dictionary-encoded execution (op 5)
        dict_cases = [
            ("low_card_edges", [INT64_MIN, -5, 100, 101, 250, INT64_MAX], 2051),
            ("all_fail_dict", [-100, 0, 50, 100], 512),
            ("all_pass_dict", [101, 500, INT64_MAX], 512),
            ("high_card_2048", [rng.randint(-500, 500) for _ in range(2048)], 4097),
        ]
        for name, d_vals, n in dict_cases:
            codes = [rng.randrange(len(d_vals)) for _ in range(n)]
            a_dec = [d_vals[code] for code in codes]
            b = [rng.randint(-10000, 10000) for _ in range(n)]
            c = [rng.randint(-200, 1000) for _ in range(n)]
            bm = make_bm([rng.randint(0, 3) != 0 for _ in range(n)])
            exp = ref_filter_project(a_dec, b, c, bm)
            got = client.run_dict(d_vals, codes, b, c, bm)
            assert got == exp, f"Dict mismatch on {name}"
        # Invalid out-of-bounds code must be rejected cleanly
        client.run_dict([10, 200], [0, 2], [1, 2], [0, 0], make_bm([True, True]), expect_err=True)
        print("Direct Dictionary-encoded tests PASSED (4 suites + out-of-bounds code rejection)")

        # 4c. Direct RLE-encoded execution (op 6)
        rle_cases = [
            ("empty_and_edge_runs", [INT64_MIN, -5, 100, 101, 200, INT64_MAX], [0, 500, 0, 1, 2048, 7]),
            ("all_fail_giant_run", [-50, 100], [4096, 1024]),
            ("alternating_runs", [(-10 if r % 2 == 0 else 101 + r) for r in range(64)], [rng.randint(0, 128) for _ in range(64)]),
            ("single_row_runs", [100, 101, -1, 500], [1, 1, 1, 1]),
        ]
        for name, r_vals, r_lens in rle_cases:
            a_dec = []
            for v, rl in zip(r_vals, r_lens):
                a_dec.extend([v] * rl)
            n = len(a_dec)
            b = [rng.randint(-10000, 10000) for _ in range(n)]
            c = [rng.randint(-200, 1000) for _ in range(n)]
            bm = make_bm([rng.randint(0, 3) != 0 for _ in range(n)])
            exp = ref_filter_project(a_dec, b, c, bm)
            got = client.run_rle(r_vals, r_lens, b, c, bm)
            assert got == exp, f"RLE mismatch on {name}"
        # Mismatched total run length must be rejected cleanly
        client.run_rle([101], [5], [1, 2, 3], [0, 0, 0], make_bm([True, True, True]), n_override=3, expect_err=True)
        print("Direct RLE-encoded tests PASSED (4 suites incl. zero-len & O(1) fail-skip + bad-len rejection)")
    finally:
        client.close()

    if args.mutations:
        run_mutations()


if __name__ == "__main__":
    main()
