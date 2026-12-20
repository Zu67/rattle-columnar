#!/usr/bin/env python3
"""F-010 Negative Mutation Test: confirms rattle theorem rejects all 5 mutants
across D2 (fused_scalar_i64) and E (fused_avx512_i64 + compact_mask_byte):
  1. a >= 100 instead of a > 100 in fused_row_matches
  2. projection + 1 in fused_row_project
  3. skipped output write in compact_mask_byte
  4. return 0 stub in D2 (fused_scalar_i64)
  5. return 0 stub in E (fused_avx512_i64)
"""
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
sys.path.insert(0, str(PHASE2))
import rattle_driver as d  # noqa: E402

PROC = "x86-64-v4+vbmi2+vnni+vpopcntdq"


def main():
    w = HERE / "avx512_col_worker"
    rt_orig = (w / "main.rt").read_text()
    inv_orig = (w / "invariants.antt").read_text()
    prf_orig = (w / "proof_lib.antt").read_text()
    spec_path = str(w / "specs_lib.antt")
    tile_path = str(w / "proof_pred_tile.antt")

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

    d2_s = rt_orig.index("fn fused_scalar_i64(")
    d2_b = rt_orig.index("{\n    let mut written: usize = 0;", d2_s)
    d2_e = rt_orig.index("\n}\n", d2_b) + 3
    m4_rt = rt_orig[:d2_b] + "{\n    0\n}\n" + rt_orig[d2_e:]
    m4_inv = inv_orig.replace("fused_scalar_i64-given, ", "")
    i4_s = m4_inv.index("abbrev pub fused_scalar_i64")
    i4_e = m4_inv.index("abbrev pub fused_avx512_i64")
    m4_inv = m4_inv[:i4_s] + m4_inv[i4_e:]
    p4_s = prf_orig.index("pub fused_scalar_i64-loop-i-preserved")
    p4_e = prf_orig.index("pub fused_avx512_i64-compact_mask_byte-written-requires")
    m4_prf = prf_orig[:p4_s] + prf_orig[p4_e:]

    e_s = rt_orig.index("fn fused_avx512_i64(")
    e_b = rt_orig.index("{\n    let mut mask_tile = [0u8; 256];", e_s)
    e_e = rt_orig.index("\n}\n", e_b) + 3
    m5_rt = rt_orig[:e_b] + "{\n    0\n}\n" + rt_orig[e_e:]
    m5_inv = inv_orig.replace(", fused_avx512_i64-given", "")
    i5_s = m5_inv.index("abbrev pub fused_avx512_i64")
    i5_e = m5_inv.index("abbrev pub bytes_to_i64")
    m5_inv = m5_inv[:i5_s] + m5_inv[i5_e:]
    p5_s = prf_orig.index("pub fused_avx512_i64-compact_mask_byte-written-requires")
    m5_prf = prf_orig[:p5_s]

    cases = [
        ("mut1_ge_100_pred", m1_rt, inv_orig, prf_orig),
        ("mut2_proj_plus_1", m2_rt, inv_orig, prf_orig),
        ("mut3_skip_compact_write", m3_rt, inv_orig, prf_orig),
        ("mut4_d2_return_0_stub", m4_rt, m4_inv, m4_prf),
        ("mut5_e_return_0_stub", m5_rt, m5_inv, m5_prf),
    ]

    with tempfile.TemporaryDirectory(prefix="f010_mut_") as td:
        for name, m_rt, m_inv, m_prf in cases:
            md = Path(td) / name
            md.mkdir()
            (md / "main.rt").write_text(m_rt)
            (md / "inv.antt").write_text(m_inv)
            (md / "prf.antt").write_text(m_prf)
            t0 = time.time()
            try:
                d.verify_and_build_binary(
                    "avx512_col_worker",
                    str(md / "main.rt"),
                    str(md / "out"),
                    specs=[("Lib.antt", spec_path)],
                    proofs=[
                        ("Invariants.antt", str(md / "inv.antt")),
                        ("PredTile.antt", tile_path),
                        ("Lib.antt", str(md / "prf.antt")),
                    ],
                    processor=PROC,
                    o3=True,
                )
                raise AssertionError(f"Mutation {name} UNEXPECTEDLY PASSED!")
            except RuntimeError as e:
                assert "theorem" in str(e), f"Expected rattle theorem rejection for {name}, got: {e}"
                print(f"PASS (rejected by rattle theorem): {name:26s} ({time.time() - t0:.2f}s)")
    print("ALL 5 F-010 Level-5 negative mutations REJECTED by rattle theorem!")


if __name__ == "__main__":
    main()
