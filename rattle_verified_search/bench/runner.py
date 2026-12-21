"""Benchmark only surviving verified executables.

Randomized trial order, warmup + multi-trial timing, GB/s, Mrows/s, VmHWM,
and strict bit-for-bit SHA-256 parity against the locked Python oracle.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

from rattle_verified_search import SIMULATED_CI_LABEL
from rattle_verified_search.bench.oracle import filtered_affine_oracle, masked_dot_oracle
from rattle_verified_search.bench.stats import summarize_trials
from rattle_verified_search.bench.workloads import AffineWorkload, ReduceWorkload
from rattle_verified_search.spec.lock import sha256_file, verify_spec_integrity
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import BenchResult, VerifyResult


class BenchError(Exception):
    pass


def _oracle_bytes(spec_id: str, workload: AffineWorkload | ReduceWorkload) -> bytes:
    if spec_id == FILTERED_AFFINE_ID:
        assert isinstance(workload, AffineWorkload)
        return filtered_affine_oracle(workload.a, workload.b, workload.c, workload.b_valid).to_bytes()
    if spec_id == MASKED_REDUCTION_ID:
        assert isinstance(workload, ReduceWorkload)
        return masked_dot_oracle(
            workload.a, workload.b, workload.a_valid, workload.b_valid, workload.flags
        ).to_bytes()
    raise KeyError(spec_id)


def run_once(binary: Path, payload: bytes) -> bytes:
    p = subprocess.run([str(binary), "once"], input=payload, capture_output=True, check=False)
    if p.returncode != 0:
        raise BenchError(f"{binary} once failed rc={p.returncode} {p.stderr[-500:]!r}")
    return p.stdout


def run_bench_json(binary: Path, payload: bytes, *, warmup: int, trials: int) -> dict:
    p = subprocess.run(
        [str(binary), "bench", f"--warmup={warmup}", f"--trials={trials}"],
        input=payload,
        capture_output=True,
        check=False,
    )
    if p.returncode != 0:
        raise BenchError(f"{binary} bench failed rc={p.returncode} {p.stderr[-500:]!r}")
    text = p.stdout.decode("utf-8").strip().splitlines()[-1]
    return json.loads(text)


def bench_verified(
    verified: list[VerifyResult],
    spec_id: str,
    workload: AffineWorkload | ReduceWorkload,
    *,
    warmup: int = 2,
    trials: int = 7,
    seed: int = 7,
    spec_root: Path | None = None,
) -> list[BenchResult]:
    verify_spec_integrity(spec_root)
    payload = workload.to_bytes()
    oracle = _oracle_bytes(spec_id, workload)
    oracle_sha = __import__("hashlib").sha256(oracle).hexdigest()
    order = [v for v in verified if v.accepted and v.executable_path]
    rng = random.Random(seed)
    rng.shuffle(order)
    results: list[BenchResult] = []
    for v in order:
        binary = Path(v.executable_path)  # type: ignore[arg-type]
        got = run_once(binary, payload)
        got_sha = __import__("hashlib").sha256(got).hexdigest()
        parity = got == oracle
        if not parity:
            # Verified-but-divergent must not enter the cache.
            continue
        js = run_bench_json(binary, payload, warmup=warmup, trials=trials)
        if js.get("label") != SIMULATED_CI_LABEL and v.simulated:
            raise BenchError("simulated executable missing SIMULATED_CI_ONLY label")
        if (not v.simulated) and js.get("label") == SIMULATED_CI_LABEL:
            raise BenchError("refusing to mix SIMULATED_CI_ONLY timings into a rattle report")
        trials_ns = [float(x) for x in js["trials_ns"]]
        rss = int(js.get("vmhwm_kb") or 0)
        stats = summarize_trials(
            trials_ns,
            warmup=warmup,
            bytes_touched=workload.bytes_touched(),
            rows=workload.n,
            peak_rss_kb=rss,
            seed=seed,
        )
        results.append(
            BenchResult(
                candidate_id=v.candidate_id,
                spec_id=spec_id,
                stats=stats,
                output_sha256=got_sha,
                oracle_sha256=oracle_sha,
                parity_ok=True,
                executable_sha256=v.executable_sha256 or sha256_file(binary),
                provenance=v.provenance,
                workload_signature=workload.signature.as_dict(),
            )
        )
    return results


def pick_winner(results: list[BenchResult]) -> BenchResult | None:
    ok = [r for r in results if r.parity_ok]
    if not ok:
        return None
    return min(ok, key=lambda r: (r.stats.p50_ns, r.candidate_id))
