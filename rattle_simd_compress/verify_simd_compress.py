#!/usr/bin/env python3
"""End-to-end verification, disassembly audit, runtime test, and negative mutation
suite for rattle_simd_compress (Milestone G2-A).

Usage:
    python3 rattle_simd_compress/verify_simd_compress.py
    python3 rattle_simd_compress/verify_simd_compress.py --mutations
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "phase2"))
import rattle_driver as d  # noqa: E402

PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"

FORBIDDEN_TOKENS = ("axiom", "admit", "sorry", "postulate", "unsafe", "trusted")

EXPECTED_COMPRESS_MNEMONICS = (
    "vpcompressq",
    "vpcompressd",
    "popcnt",
    "pext",
    "vpcmpltq",
    "vpcmpltd",
)


def audit_zero_escape_hatches() -> None:
    files = sorted(list(HERE.rglob("*.rt")) + list(HERE.rglob("*.antt")))
    word_re = re.compile(r"\b(" + "|".join(FORBIDDEN_TOKENS) + r")\b")
    for p in files:
        for lineno, line in enumerate(p.read_text().splitlines(), 1):
            stripped = line.split("--", 1)[0].split("//", 1)[0]
            m = word_re.search(stripped)
            if m:
                raise AssertionError(f"Forbidden token {m.group(1)!r} at {p}:{lineno}: {line}")
    # Also verify zero RattleAssembly imports in harness/
    for p in sorted((HERE / "harness").rglob("*.antt")):
        txt = p.read_text()
        for lineno, line in enumerate(txt.splitlines(), 1):
            stripped = line.split("--", 1)[0]
            if "RattleAssembly" in stripped:
                raise AssertionError(f"Unexpected RattleAssembly import in harness at {p}:{lineno}")
    print(f"Trust audit PASSED: 0 forbidden tokens across {len(files)} .rt/.antt files, 0 RattleAssembly imports in harness/")


def audit_disassembly(binary_path: str) -> dict:
    out = subprocess.check_output(["objdump", "-d", binary_path], text=True)
    counts = {m: 0 for m in EXPECTED_COMPRESS_MNEMONICS}
    unsigned_cmp_count = 0
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ins = parts[2].strip()
        if not ins:
            continue
        mnem = ins.split()[0]
        if mnem in counts:
            counts[mnem] += 1
        elif mnem.startswith("vpcmpltu") or mnem.startswith("vpcmpgtu"):
            unsigned_cmp_count += 1

    panic_abort_count = out.count("core::panicking::abort")
    print("Disassembly SIMD instruction counts:", json.dumps(counts))
    print(
        f"Disassembly safety checks: unsigned_vec_cmp={unsigned_cmp_count}, "
        f"core::panicking::abort={panic_abort_count}"
    )

    missing = [m for m, c in counts.items() if c == 0]
    assert not missing, f"Expected SIMD instructions missing from -O3 binary: {missing}"
    assert unsigned_cmp_count == 0, f"Unexpected unsigned vector compare in binary: {unsigned_cmp_count}"
    assert panic_abort_count == 0, f"Unexpected core::panicking::abort in binary: {panic_abort_count}"
    return counts


def run_mutations() -> None:
    lib_rt = (HERE / "src/lib.rt").read_text()
    spec_path = str(HERE / "specs/Lib.antt")
    proof_path = str(HERE / "proofs/Lib.antt")

    cases = [
        (
            "mut1_wrong_mask_compress_i64",
            lib_rt.replace(
                "            and rdx (imm 255),\n            kmovq k1 rdx,\n            vmovdqu64 zmm0 (at rsi 0),",
                "            and rdx (imm 127),\n            kmovq k1 rdx,\n            vmovdqu64 zmm0 (at rsi 0),",
                1,
            ),
        ),
        (
            "mut2_wrong_popcount_i64",
            lib_rt.replace(
                "            vmovdqu64 (at rdi 0) zmm1,\n            popcnt rax rdx,",
                "            vmovdqu64 (at rdi 0) zmm1,\n            and rdx (imm 127),\n            popcnt rax rdx,",
                1,
            ),
        ),
        (
            "mut3_missing_vpcompressq_i64",
            lib_rt.replace(
                "            vpcompressq zmm1 k1 zmm0,\n            vmovdqu64 (at rdi 0) zmm1,",
                "            vmovdqu64 (at rdi 0) zmm0,",
                1,
            ),
        ),
        (
            "mut4_broken_compress_mask_uncompacted",
            lib_rt.replace(
                "            pext rax rdi rsi,",
                "            and rdi rsi,\n            pext rax rdi rdi,",
                1,
            ),
        ),
        (
            "mut5_missing_vpcompressd_i32",
            lib_rt.replace(
                "            vpcompressd zmm1 k1 zmm0,\n            vmovdqu32 (at rdi 0) ymm1,",
                "            vmovdqu32 (at rdi 0) ymm0,",
                1,
            ),
        ),
    ]

    for name, mutated in cases:
        assert mutated != lib_rt, f"Mutation {name} did not change src/lib.rt!"

    with tempfile.TemporaryDirectory(prefix="rattle_simd_compress_mut_") as td:
        for name, mutated in cases:
            mdir = Path(td) / name
            mdir.mkdir()
            m_rt = mdir / "lib.rt"
            m_rt.write_text(mutated)
            t0 = time.time()
            try:
                d.verify_library(
                    crate_name="rattle_simd_compress",
                    root_rt=str(m_rt),
                    out_dir=str(mdir / "out"),
                    specs=[("Lib.antt", spec_path)],
                    proofs=[("Lib.antt", proof_path)],
                    processor=PROCESSOR,
                    threads=8,
                )
                raise AssertionError(f"Mutation {name} UNEXPECTEDLY PASSED verification!")
            except RuntimeError as e:
                dt = time.time() - t0
                first_err = next(
                    (l.strip() for l in str(e).splitlines() if "error:" in l),
                    "rejected",
                )
                print(f"MUTATION {name}: REJECTED ({dt:.2f}s) -- {first_err[:120]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/tmp/rattle-simd-compress-verify")
    ap.add_argument("--mutations", action="store_true")
    args = ap.parse_args()

    audit_zero_escape_hatches()

    work = Path(args.work_dir)
    lib_g1 = d.verify_library(
        crate_name="rattle_simd_lib",
        root_rt=str(REPO / "rattle_simd_lib/src/lib.rt"),
        out_dir=str(work / "rattle_simd_lib"),
        specs=[("Lib.antt", str(REPO / "rattle_simd_lib/specs/Lib.antt"))],
        proofs=[("Lib.antt", str(REPO / "rattle_simd_lib/proofs/Lib.antt"))],
        processor=PROCESSOR,
        threads=8,
    )
    print("rattle_simd_lib (G1 dep) verify_library OK:", json.dumps(lib_g1["timings"]))

    lib_g2 = d.verify_library(
        crate_name="rattle_simd_compress",
        root_rt=str(HERE / "src/lib.rt"),
        out_dir=str(work / "rattle_simd_compress"),
        specs=[("Lib.antt", str(HERE / "specs/Lib.antt"))],
        proofs=[("Lib.antt", str(HERE / "proofs/Lib.antt"))],
        processor=PROCESSOR,
        threads=8,
    )
    print("rattle_simd_compress verify_library OK:", json.dumps(lib_g2["timings"]))

    har = HERE / "harness"
    bin_info = d.verify_and_build_binary(
        crate_name="harness",
        root_rt=str(har / "src/main.rt"),
        out_dir=str(work / "harness"),
        deps=[lib_g1, lib_g2],
        specs=[("Lib.antt", str(har / "specs/Lib.antt"))],
        proofs=[("Lib.antt", str(har / "proofs/Lib.antt"))],
        processor=PROCESSOR,
        o3=True,
        threads=8,
    )
    print("harness verdict -O3 OK:", json.dumps(bin_info["timings"]))

    audit_disassembly(bin_info["binary"])

    rc = subprocess.run([bin_info["binary"]], check=False).returncode
    assert rc == 0, f"harness exited with non-zero code {rc}"
    print(
        "harness runtime test PASSED "
        "(all 256 masks for popcount8/v_compress_i64/v_compress_i32, "
        "all 65,536 pairs for v_compress_mask, + nullable i64/i32 Filter composition, exit code 0)"
    )

    if args.mutations:
        run_mutations()


if __name__ == "__main__":
    main()
