"""Bit-exact oracle parity against locked Python oracle.

Used by the live rattle gate (op=1 pipe) BEFORE `accepted=True`, and by
`bench_verified` as a second line of defense. Dry-run C twins use the `once`
argv protocol in dry_run.py instead.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

from rattle_verified_search.bench.oracle import filtered_affine_oracle, masked_dot_oracle
from rattle_verified_search.bench.workloads import (
    AffineWorkload,
    ReduceWorkload,
    generate_affine_workload,
    generate_reduce_workload,
    killer_affine_workloads,
    killer_reduce_workloads,
)
from rattle_verified_search.spec.lock import sha256_bytes
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import EntropyClass


class ParityError(Exception):
    pass


def _read_exact(stream, n: int) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        part = stream.read(n - got)
        if not part:
            raise ParityError(f"unexpected EOF reading {n} bytes (got {got})")
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def run_rattle_op1(binary: Path, spec_id: str, payload: bytes, *, timeout: float = 30.0) -> bytes:
    """Execute a `rattle verdict -O3` binary once via the locked harness pipe.

    Protocol: op=1 + payload -> exact binary output (identical to oracle wire format).
    """
    proc = subprocess.Popen(
        [str(binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(b"\x01")
        proc.stdin.write(payload)
        proc.stdin.flush()
        if spec_id == FILTERED_AFFINE_ID:
            hdr = _read_exact(proc.stdout, 4)
            cnt = struct.unpack("<I", hdr)[0]
            body = _read_exact(proc.stdout, cnt * 9) if cnt else b""
            got = hdr + body
        elif spec_id == MASKED_REDUCTION_ID:
            got = _read_exact(proc.stdout, 9)
        else:
            raise KeyError(spec_id)
        proc.stdin.close()
        rc = proc.wait(timeout=timeout)
        if rc not in (0,):
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            # Harness exits 0 on subsequent EOF; some builds exit 0 after op=1
            # once stdin is closed. Non-zero is a hard miss.
            if rc != 0:
                raise ParityError(f"{binary} op=1 exited rc={rc}: {err[-400:]}")
        return got
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def oracle_bytes(spec_id: str, workload: AffineWorkload | ReduceWorkload) -> bytes:
    if spec_id == FILTERED_AFFINE_ID:
        assert isinstance(workload, AffineWorkload)
        return filtered_affine_oracle(workload.a, workload.b, workload.c, workload.b_valid).to_bytes()
    if spec_id == MASKED_REDUCTION_ID:
        assert isinstance(workload, ReduceWorkload)
        return masked_dot_oracle(
            workload.a, workload.b, workload.a_valid, workload.b_valid, workload.flags
        ).to_bytes()
    raise KeyError(spec_id)


def parity_workloads(spec_id: str) -> list[AffineWorkload | ReduceWorkload]:
    if spec_id == FILTERED_AFFINE_ID:
        return [
            *killer_affine_workloads(),
            generate_affine_workload(
                size=2048, seed=12345, selectivity=0.25, null_rate=0.2, entropy=EntropyClass.RANDOM
            ),
        ]
    if spec_id == MASKED_REDUCTION_ID:
        return [
            *killer_reduce_workloads(),
            generate_reduce_workload(
                size=2048, seed=12345, selectivity=0.25, null_rate=0.2, entropy=EntropyClass.RANDOM
            ),
        ]
    raise KeyError(spec_id)


def check_rattle_oracle_parity(binary: Path, spec_id: str) -> tuple[bool, str]:
    """Run op=1 against killer + random workloads; require bit-exact oracle match."""
    msgs: list[str] = []
    ok_all = True
    for wl in parity_workloads(spec_id):
        ref = oracle_bytes(spec_id, wl)
        try:
            got = run_rattle_op1(binary, spec_id, wl.to_bytes())
        except ParityError as e:
            ok_all = False
            msgs.append(f"n={wl.n} error={e}")
            continue
        ok = got == ref
        ok_all = ok_all and ok
        msgs.append(
            f"n={wl.n} sha_got={sha256_bytes(got)} sha_ref={sha256_bytes(ref)} match={ok}"
        )
    return ok_all, "rattle_op1_oracle " + "; ".join(msgs)
