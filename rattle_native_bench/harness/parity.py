"""Bit-for-bit parity against the locked oracle (canonical blob + SHA-256)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from rattle_native_bench.datasets.format import result_digest
from rattle_native_bench.workloads.oracle import run_oracle


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_blob(got: bytes, expected: bytes) -> dict:
    ok = got == expected
    return {
        "ok": ok,
        "status": "PASS" if ok else "PARITY_FAIL",
        "got_sha256": sha256_bytes(got),
        "ref_sha256": sha256_bytes(expected),
        "got_len": len(got),
        "ref_len": len(expected),
    }


def oracle_digest(workload: str, ds) -> tuple[bytes, str]:
    blob = run_oracle(workload, ds)
    return blob, result_digest(blob)
