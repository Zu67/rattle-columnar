#!/usr/bin/env python3
"""Verify Track-1 Rattle workers with `rattle theorem` + `rattle verdict -O3`.

Writes `work/proof_manifest.json` with `proved`, `theorem_path`, and
`binary_sha256` for each crate.

Exit codes:
  0  both crates PASS, or the toolchain is absent (both SKIPPED)
  1  trust-audit fail, OR scalar FAIL, OR simd FAIL
     (never exit 0 when SIMD fails while scalar passed)

Never uses --unproved, axiom, admit, sorry, postulate, unsafe, or trusted.

Proofs are Level-3 memory-safety & termination, not functional equivalence
to the Track-1 oracle. See proof_meta.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # git root (rattle-columnar)
sys.path.insert(0, str(REPO / "phase2"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

try:
    from rattle_native_bench.baselines.rattle.proof_meta import (  # noqa: E402
        MANIFEST_NAME,
        PROOF_LEVEL,
        PROOF_LEVEL_NOTE,
        SIMD_SCOPE,
    )
except ImportError:  # running as a loose script
    from proof_meta import (  # noqa: E402
        MANIFEST_NAME,
        PROOF_LEVEL,
        PROOF_LEVEL_NOTE,
        SIMD_SCOPE,
    )

FORBIDDEN = ("axiom", "admit", "sorry", "postulate", "unsafe", "trusted")

SCALAR_BIN = "track1_rattle_scalar"
SIMD_BIN = "track1_rattle_simd"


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


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_binary(out_dir: Path, crate_name: str) -> Path | None:
    candidates = [
        out_dir / crate_name,
        out_dir / f"{crate_name}.elf",
        out_dir / "a.out",
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    if out_dir.is_dir():
        for c in sorted(out_dir.iterdir()):
            if c.is_file() and os.access(c, os.X_OK) and not c.name.startswith("."):
                return c
    return None


def _crate_record(label: str, status: str, theorem_path: Path, binary: Path | None, reason: str | None = None) -> dict:
    proved = status == "PASS" and binary is not None
    return {
        "label": label,
        "status": status,
        "proved": bool(proved),
        "theorem_path": str(theorem_path),
        "binary_path": str(binary) if binary else None,
        "binary_sha256": sha256_file(binary) if binary else None,
        "proof_level": PROOF_LEVEL,
        "reason": reason,
    }


def write_manifest(work: Path, records: dict[str, dict], extra: dict) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    manifest = {
        "proof_level": PROOF_LEVEL,
        "proof_level_note": PROOF_LEVEL_NOTE,
        "not_functional_equivalence": True,
        "simd_scope": dict(SIMD_SCOPE),
        "binaries": records,
        **extra,
    }
    path = work / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def _failed(status: str) -> bool:
    return str(status).startswith("FAIL")


def main() -> int:
    status = {
        "rattle_available": False,
        "trust_audit": "pending",
        "scalar": "SKIPPED",
        "simd": "SKIPPED",
        "proof_level": PROOF_LEVEL,
        "proof_level_note": PROOF_LEVEL_NOTE,
        "simd_scope": dict(SIMD_SCOPE),
    }
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    scalar_th = HERE / "scalar/invariants.antt"
    simd_th = HERE / "simd/invariants.antt"
    records = {
        "scalar": _crate_record("scalar", "SKIPPED", scalar_th, None, "pending"),
        "simd": _crate_record("simd", "SKIPPED", simd_th, None, "pending"),
    }

    errs = audit_sources()
    if errs:
        status["trust_audit"] = "FAIL"
        status["errors"] = errs
        records["scalar"]["status"] = "FAIL"
        records["scalar"]["reason"] = "trust_audit"
        records["simd"]["status"] = "FAIL"
        records["simd"]["reason"] = "trust_audit"
        write_manifest(work, records, {"rattle_available": False, "trust_audit": "FAIL", "errors": errs})
        print(json.dumps(status, indent=2))
        return 1
    status["trust_audit"] = "PASS"

    ok, path = rattle_available()
    status["rattle_available"] = ok
    status["rattle_bin"] = path
    if not ok:
        reason = (
            "rattle toolchain not installed on this VM; sources are ready for "
            "`rattle theorem` + `rattle verdict -O3` on the live box "
            "(export RATTLE_ROOT). Zero --unproved. Proofs are Level-3 "
            "memory-safety & termination, not functional equivalence."
        )
        status["reason"] = reason
        records["scalar"] = _crate_record("scalar", "SKIPPED", scalar_th, None, reason)
        records["simd"] = _crate_record("simd", "SKIPPED", simd_th, None, reason)
        write_manifest(work, records, {
            "rattle_available": False,
            "trust_audit": "PASS",
            "reason": reason,
        })
        print(json.dumps(status, indent=2))
        return 0

    import rattle_driver as d

    scalar_bin = None
    simd_bin = None
    try:
        d.verify_and_build_binary(
            crate_name=SCALAR_BIN,
            root_rt=str(HERE / "scalar/src/main.rt"),
            out_dir=str(work / "scalar"),
            proofs=[("invariants", str(scalar_th))],
            o3=True,
        )
        scalar_bin = _find_binary(work / "scalar", SCALAR_BIN)
        status["scalar"] = "PASS" if scalar_bin else "FAIL: binary not produced"
    except Exception as e:  # noqa: BLE001
        status["scalar"] = f"FAIL: {e}"

    try:
        d.verify_and_build_binary(
            crate_name=SIMD_BIN,
            root_rt=str(HERE / "simd/src/main.rt"),
            out_dir=str(work / "simd"),
            proofs=[("invariants", str(simd_th))],
            o3=True,
            processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
        )
        simd_bin = _find_binary(work / "simd", SIMD_BIN)
        status["simd"] = "PASS" if simd_bin else "FAIL: binary not produced"
    except Exception as e:  # noqa: BLE001
        status["simd"] = f"FAIL: {e}"

    records["scalar"] = _crate_record(
        "scalar",
        "PASS" if status["scalar"] == "PASS" else status["scalar"],
        scalar_th,
        scalar_bin,
        None if status["scalar"] == "PASS" else status["scalar"],
    )
    records["simd"] = _crate_record(
        "simd",
        "PASS" if status["simd"] == "PASS" else status["simd"],
        simd_th,
        simd_bin,
        None if status["simd"] == "PASS" else status["simd"],
    )
    write_manifest(work, records, {
        "rattle_available": True,
        "trust_audit": "PASS",
        "rattle_bin": path,
    })
    print(json.dumps(status, indent=2))
    # Fail if EITHER crate failed. SKIPPED (no toolchain) already returned 0 above.
    if _failed(status["scalar"]) or _failed(status["simd"]):
        return 1
    if status["scalar"] != "PASS" or status["simd"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
