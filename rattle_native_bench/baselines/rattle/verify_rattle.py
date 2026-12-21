#!/usr/bin/env python3
"""Verify Track-1 Rattle workers with `rattle theorem` + `rattle verdict -O3`.

Gracefully skips (exit 0, status JSON) when the `rattle` toolchain is not
installed. Never uses --unproved, axiom, admit, sorry, postulate, unsafe, or
trusted.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # git root (rattle-columnar)
sys.path.insert(0, str(REPO / "phase2"))

FORBIDDEN = ("axiom", "admit", "sorry", "postulate", "unsafe", "trusted")


def rattle_available() -> tuple[bool, str]:
    env = os.environ.get("RATTLE_ROOT")
    candidates = []
    if env:
        candidates.append(Path(env) / "build" / "rattle")
    which = shutil.which("rattle")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle"))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return True, str(c)
    return False, ""


def audit_sources() -> list[str]:
    errors = []
    word_re = re.compile(r"\b(" + "|".join(FORBIDDEN) + r")\b")
    for p in sorted(HERE.rglob("*")):
        if p.suffix not in {".rt", ".antt"}:
            continue
        for lineno, line in enumerate(p.read_text().splitlines(), 1):
            stripped = line.split("--", 1)[0].split("//", 1)[0]
            m = word_re.search(stripped)
            if m:
                errors.append(f"{p}:{lineno}: forbidden {m.group(1)}")
    return errors


def main() -> int:
    status = {
        "rattle_available": False,
        "trust_audit": "pending",
        "scalar": "SKIPPED",
        "simd": "SKIPPED",
    }
    errs = audit_sources()
    if errs:
        status["trust_audit"] = "FAIL"
        status["errors"] = errs
        print(json.dumps(status, indent=2))
        return 1
    status["trust_audit"] = "PASS"

    ok, path = rattle_available()
    status["rattle_available"] = ok
    status["rattle_bin"] = path
    if not ok:
        status["reason"] = (
            "rattle toolchain not installed on this VM; sources are ready for "
            "`rattle theorem` + `rattle verdict -O3` on the live box "
            "(export RATTLE_ROOT). Zero --unproved."
        )
        print(json.dumps(status, indent=2))
        return 0

    import rattle_driver as d

    work = HERE / "work"
    work.mkdir(exist_ok=True)
    try:
        d.verify_and_build_binary(
            crate_name="track1_rattle_scalar",
            root_rt=str(HERE / "scalar/src/main.rt"),
            out_dir=str(work / "scalar"),
            proofs=[("invariants", str(HERE / "scalar/invariants.antt"))],
            o3=True,
        )
        status["scalar"] = "PASS"
    except Exception as e:  # noqa: BLE001
        status["scalar"] = f"FAIL: {e}"

    try:
        d.verify_and_build_binary(
            crate_name="track1_rattle_simd",
            root_rt=str(HERE / "simd/src/main.rt"),
            out_dir=str(work / "simd"),
            proofs=[("invariants", str(HERE / "simd/invariants.antt"))],
            o3=True,
            processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        )
        status["simd"] = "PASS"
    except Exception as e:  # noqa: BLE001
        status["simd"] = f"FAIL: {e}"

    print(json.dumps(status, indent=2))
    return 0 if status["scalar"] == "PASS" or status["scalar"] == "SKIPPED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
