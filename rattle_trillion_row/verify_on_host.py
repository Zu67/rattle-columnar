#!/usr/bin/env python3
"""One-command host-box Rattle verification for Track 6 kernels.

On this Cloud VM the `rattle` binary is NOT installed. This script will:
  - hash-lock the .rt/.antt sources
  - if rattle is found (RATTLE_BIN, RATTLE_ROOT/build/rattle, or PATH), run
    `rattle theorem` + `rattle verdict -O3` via phase2/rattle_driver.py
  - otherwise print PENDING_HOST_RATTLE_VERDICT and the exact command to run
    on a host that has the Rattle toolchain.

Usage (host box with rattle):
    python3 rattle_trillion_row/verify_on_host.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
K = ROOT / "kernels"
RESULTS = ROOT / "results"
LOCK = K / "spec_lock.sha256"
PROC = "x86-64-v4+vbmi2+vnni+vpopcntdq"


def find_rattle() -> Path | None:
    env = os.environ.get("RATTLE_BIN")
    if env and Path(env).exists():
        return Path(env)
    w = shutil.which("rattle")
    if w:
        return Path(w)
    rr = os.environ.get("RATTLE_ROOT")
    if rr:
        cand = Path(rr) / "build" / "rattle"
        if cand.exists():
            return cand
    default = Path("/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle")
    if default.exists():
        return default
    return None


def write_lock() -> str:
    files = sorted(p for p in K.rglob("*") if p.suffix in {".rt", ".antt"} and p.is_file())
    lines = []
    h_all = hashlib.sha256()
    for p in files:
        data = p.read_bytes()
        d = hashlib.sha256(data).hexdigest()
        rel = p.relative_to(K).as_posix()
        lines.append(f"{d}  {rel}")
        h_all.update(rel.encode())
        h_all.update(b"\0")
        h_all.update(data)
    lines.append(f"{h_all.hexdigest()}  *AGGREGATE*")
    text = "\n".join(lines) + "\n"
    LOCK.write_text(text)
    return text


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    lock = write_lock()
    print("spec lock written:", LOCK)
    print(lock)

    rattle = find_rattle()
    report = {
        "rattle_binary": str(rattle) if rattle else None,
        "status": "PENDING_HOST_RATTLE_VERDICT" if rattle is None else "RUNNING",
        "processor": PROC,
        "crate": "trillion_kernels",
        "verified": "per-tile kernels only (scalar/AVX2/AVX-512 fused filter+project)",
        "unverified": "pthread orchestration, affinity, partitioning, reduction merge, generation",
        "host_command": "python3 rattle_trillion_row/verify_on_host.py",
    }
    if rattle is None:
        print("RATTLE STATUS: PENDING_HOST_RATTLE_VERDICT")
        print("This VM has no `rattle` binary (which rattle / RATTLE_BIN / RATTLE_ROOT all empty).")
        print("On the host box that has the Rattle toolchain:")
        print("  export RATTLE_ROOT=/path/to/rattle")
        print("  export RATTLE_BIN=$RATTLE_ROOT/build/rattle")
        print("  python3 rattle_trillion_row/verify_on_host.py")
        print("That runs rattle theorem + rattle verdict -O3 --processor", PROC)
        (RESULTS / "rattle_verify.json").write_text(json.dumps(report, indent=2) + "\n")
        return 0

    sys.path.insert(0, str(REPO / "phase2"))
    import rattle_driver as d  # noqa: E402

    d.RATTLE_BIN = rattle
    out_dir = ROOT / "work" / "trillion_kernels_verify"
    specs = [("Lib.antt", str(K / "specs" / "Lib.antt"))]
    proofs = [
        ( "Invariants.antt", str(K / "proofs" / "Invariants.antt")),
        ( "Lib.antt", str(K / "proofs" / "Lib.antt")),
        ( "PredTileAvx512.antt", str(K / "proofs" / "PredTileAvx512.antt")),
        ( "PredTileAvx2.antt", str(K / "proofs" / "PredTileAvx2.antt")),
    ]
    print("running rattle theorem + verdict -O3 ...")
    result = d.verify_and_build_binary(
        "trillion_kernels",
        str(K / "main.rt"),
        str(out_dir),
        specs=specs,
        proofs=proofs,
        o3=True,
        processor=PROC,
    )
    report["status"] = "VERDICT_OK"
    report["result"] = {k: (str(v) if not isinstance(v, dict) else v) for k, v in result.items()}
    (RESULTS / "rattle_verify.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
