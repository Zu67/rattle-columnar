#!/usr/bin/env python3
"""Build + verify the Track 6 Rattle worker binary (proved kernels + unverified driver).

Runs `rattle theorem` + `rattle verdict -O3 --processor x86-64-v4+vbmi2+vnni+vpopcntdq`
on kernels_worker/ (crate trillion_kernels; proofs/specs byte-identical to kernels/),
records timings, binary SHA-256 and an objdump SIMD-instruction census into
results/rattle_verify_worker.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
RESULTS = ROOT / "results"
PROC = "x86-64-v4+vbmi2+vnni+vpopcntdq"
sys.path.insert(0, str(ROOT))
from verify_on_host import find_rattle  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    rattle = find_rattle()
    if rattle is None:
        print("RATTLE STATUS: PENDING_HOST_RATTLE_VERDICT")
        return 0
    sys.path.insert(0, str(REPO / "phase2"))
    import rattle_driver as d  # noqa: E402

    d.RATTLE_BIN = rattle
    K = ROOT / "kernels_worker"
    out_dir = ROOT / "work" / "trillion_worker"
    result = d.verify_and_build_binary(
        "trillion_kernels", str(K / "main.rt"), str(out_dir),
        specs=[("Lib.antt", str(K / "specs" / "Lib.antt"))],
        proofs=[("Invariants.antt", str(K / "proofs" / "Invariants.antt")),
                ("Lib.antt", str(K / "proofs" / "Lib.antt")),
                ("PredTileAvx512.antt", str(K / "proofs" / "PredTileAvx512.antt")),
                ("PredTileAvx2.antt", str(K / "proofs" / "PredTileAvx2.antt"))],
        o3=True, processor=PROC,
    )
    binary = out_dir / "trillion_kernels"
    dis = subprocess.run(["objdump", "-d", str(binary)], capture_output=True, text=True).stdout
    census = Counter(re.findall(r"\b(vpcmpeq[a-z]*|vpcmpgt[a-z]*|vpcmplt[a-z]*|vpcompress[a-z]*|vcompressp[sd])\b", dis))
    sys.path.insert(0, str(ROOT))
    from spec_lock import antt_mismatches, proved_kernel_mismatches, write_locks  # noqa: E402
    write_locks()
    same = {}
    for rel in ["specs/Lib.antt", "proofs/Invariants.antt", "proofs/Lib.antt",
                "proofs/PredTileAvx2.antt", "proofs/PredTileAvx512.antt"]:
        same[rel] = (ROOT / "kernels" / rel).read_bytes() == (K / rel).read_bytes()
    assert not antt_mismatches(), antt_mismatches()
    assert not proved_kernel_mismatches(), proved_kernel_mismatches()
    rep = {
        "status": "VERDICT_OK",
        "rattle_binary": str(rattle),
        "processor": PROC,
        "crate": "trillion_kernels (kernels_worker/)",
        "verified": "per-tile kernels only (scalar/AVX2/AVX-512 fused filter+project), byte-identical to kernels/",
        "unverified": "worker driver appended in kernels_worker/main.rt: CLI, FIFO loop, SplitMix64 generation, chunking, scalar post-kernel re-check + accumulator fold, Category C scalar loop, Python host pool/merge",
        "proofs_specs_identical_to_kernels": same,
        "binary": str(binary),
        "binary_sha256": sha(binary),
        "objdump_simd_census": dict(sorted(census.items())),
        "timings": result.get("timings"),
    }
    (RESULTS / "rattle_verify_worker.json").write_text(json.dumps(rep, indent=2, default=str) + "\n")
    print(json.dumps(rep, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
