"""Benchmark only surviving verified executables.

Randomized trial order, warmup + multi-trial timing, GB/s, Mrows/s, VmHWM,
and strict bit-for-bit SHA-256 parity against the locked Python oracle.
"""

from __future__ import annotations

import hashlib
import json
import random
import struct
import subprocess
import time
from pathlib import Path

from rattle_verified_search.bench.oracle import filtered_affine_oracle, masked_dot_oracle
from rattle_verified_search.bench.stats import summarize_trials
from rattle_verified_search.bench.workloads import AffineWorkload, ReduceWorkload
from rattle_verified_search.spec.lock import sha256_file, verify_spec_integrity
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.bench.native import (
    NativeCompiler,
    compile_native_baseline,
    is_native_candidate_id,
    iter_native_jobs,
)
from rattle_verified_search.cache.store import CacheIntegrityError
from rattle_verified_search.types import BenchResult, VerifyResult

NATIVE_PROVENANCE = "NATIVE_C_O3_MARCH_NATIVE"


class BenchError(Exception):
    pass


def _is_sha256_hex(value: str | None) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in value)


def _assert_pre_bench_digest(v: VerifyResult, binary: Path) -> str:
    """Re-hash the on-disk binary immediately before bench. Fail closed (F-112)."""
    recorded = v.executable_sha256
    if not _is_sha256_hex(recorded):
        raise CacheIntegrityError(
            f"AUDIT FAILED: missing or malformed executable SHA-256 for "
            f"{v.candidate_id}; refusing bench"
        )
    if not binary.is_file():
        raise CacheIntegrityError(
            f"AUDIT FAILED: missing executable for {v.candidate_id} at {binary}; "
            f"refusing bench"
        )
    got = sha256_file(binary)
    if got != recorded.lower():
        raise CacheIntegrityError(
            f"AUDIT FAILED: pre-bench executable SHA-256 mismatch for "
            f"{v.candidate_id} (recorded={recorded} on_disk={got})"
        )
    return got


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


def _read_exact(stream, n: int) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        part = stream.read(n - got)
        if not part:
            raise BenchError(f"unexpected EOF reading {n} bytes (got {got})")
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _read_proc_vmhwm_kb(pid: int) -> int:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1])
    except OSError:
        pass
    return 0


def _run_op2_parity_and_bench(
    binary: Path,
    spec_id: str,
    payload: bytes,
    *,
    warmup: int,
    trials: int,
    extra_args: tuple[str, ...] = (),
) -> tuple[bytes, list[float], int]:
    """In-process op=1 parity + op=2 timed inner loop (rattle or C `pipe`).

    Protocol:
      op=1 + payload  -> exact binary output (identical to oracle wire format)
      op=2 + u64(k)   -> run verified kernel k times in-memory, return u64
    """
    proc = subprocess.Popen(
        [str(binary), *extra_args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        # 1. Load payload + run once for bit-for-bit oracle parity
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

        # 2. Warmup + auto-calibrate inner iterations so each trial >= 5 ms
        #    (pipe round-trip overhead is ~3 us -> <0.06% of trial time).
        def _call_op2(iters: int) -> float:
            t0 = time.perf_counter_ns()
            proc.stdin.write(b"\x02" + struct.pack("<Q", iters))
            proc.stdin.flush()
            _ = _read_exact(proc.stdout, 8)
            return float(time.perf_counter_ns() - t0)

        for _ in range(max(1, warmup)):
            dt0 = _call_op2(1)

        target_ns = 5_000_000.0  # 5 ms per trial
        iters = max(1, min(1000, int(target_ns / max(dt0, 1.0))))
        if iters > 1:
            # One calibration warmup at chosen batch size
            _call_op2(iters)

        trials_ns: list[float] = []
        for _ in range(trials):
            dt = _call_op2(iters)
            trials_ns.append(dt / float(iters))

        vmhwm_kb = _read_proc_vmhwm_kb(proc.pid)
        proc.stdin.close()
        rc = proc.wait(timeout=10)
        if rc != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise BenchError(f"{binary} exited rc={rc}: {err[-400:]}")
        return got, trials_ns, vmhwm_kb
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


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
    oracle_sha = hashlib.sha256(oracle).hexdigest()
    order = [v for v in verified if v.accepted and v.executable_path]
    rng = random.Random(seed)
    rng.shuffle(order)
    results: list[BenchResult] = []
    for v in order:
        binary = Path(v.executable_path)  # type: ignore[arg-type]
        extra = ("pipe",) if v.simulated else ()
        # F-112: re-hash immediately before bench, including the no-cache case.
        # Never treat on-disk bytes as the recorded digest.
        exe_sha = _assert_pre_bench_digest(v, binary)
        got, trials_ns, rss = _run_op2_parity_and_bench(
            binary, spec_id, payload, warmup=warmup, trials=trials, extra_args=extra
        )
        got_sha = hashlib.sha256(got).hexdigest()
        if got != oracle:
            raise BenchError(
                f"AUDIT: accepted candidate {v.candidate_id} failed oracle parity "
                f"(got sha={got_sha} oracle sha={oracle_sha})"
            )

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
                executable_sha256=exe_sha,
                provenance=v.provenance,
                workload_signature=workload.signature.as_dict(),
                executable_path=str(binary),
            )
        )
    return results


def compile_all_native(
    spec_id: str,
    work_dir: Path,
    *,
    spec_root: Path | None = None,
) -> list[tuple[str, Path, NativeCompiler]]:
    """Compile every available GCC/Clang × kernel job once."""
    compiled: list[tuple[str, Path, NativeCompiler]] = []
    for job_id, kernel_id, compiler in iter_native_jobs():
        dest = work_dir / spec_id / job_id / "kernel_bin"
        compile_native_baseline(
            spec_id, dest, spec_root=spec_root, cc=compiler, kernel_id=kernel_id
        )
        compiled.append((job_id, dest, compiler))
    return compiled


def bench_native_binaries(
    compiled: list[tuple[str, Path, NativeCompiler]],
    spec_id: str,
    workload: AffineWorkload | ReduceWorkload,
    *,
    warmup: int = 2,
    trials: int = 7,
    seed: int = 7,
    spec_root: Path | None = None,
) -> list[BenchResult]:
    """Time compiled native binaries with the op=2 in-process protocol."""
    verify_spec_integrity(spec_root)
    payload = workload.to_bytes()
    oracle = _oracle_bytes(spec_id, workload)
    oracle_sha = hashlib.sha256(oracle).hexdigest()
    results: list[BenchResult] = []
    for job_id, dest, compiler in compiled:
        got, trials_ns, rss = _run_op2_parity_and_bench(
            dest,
            spec_id,
            payload,
            warmup=warmup,
            trials=trials,
            extra_args=("pipe",),
        )
        got_sha = hashlib.sha256(got).hexdigest()
        if got != oracle:
            raise BenchError(
                f"AUDIT: native C baseline {job_id} failed oracle parity "
                f"(got sha={got_sha} oracle sha={oracle_sha})"
            )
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
                candidate_id=job_id,
                spec_id=spec_id,
                stats=stats,
                output_sha256=got_sha,
                oracle_sha256=oracle_sha,
                parity_ok=True,
                executable_sha256=sha256_file(dest),
                provenance=NATIVE_PROVENANCE,
                workload_signature=workload.signature.as_dict(),
                compiler=Path(compiler.binary).name,
                compiler_version=compiler.version,
                compiler_flags=compiler.flags,
                executable_path=str(dest),
            )
        )
    return results


def bench_native_baseline(
    spec_id: str,
    workload: AffineWorkload | ReduceWorkload,
    work_dir: Path,
    *,
    warmup: int = 2,
    trials: int = 7,
    seed: int = 7,
    spec_root: Path | None = None,
) -> tuple[list[BenchResult], NativeCompiler]:
    """F-101: GCC/Clang -O3 -march=native baselines, op=2 timed."""
    compiled = compile_all_native(spec_id, work_dir, spec_root=spec_root)
    rows = bench_native_binaries(
        compiled,
        spec_id,
        workload,
        warmup=warmup,
        trials=trials,
        seed=seed,
        spec_root=spec_root,
    )
    primary_cc = compiled[0][2] if compiled else detect_native_cc_safe()
    return rows, primary_cc


def detect_native_cc_safe() -> NativeCompiler:
    from rattle_verified_search.bench.native import detect_native_cc

    return detect_native_cc()


def pick_winner(results: list[BenchResult]) -> BenchResult | None:
    ok = [
        r
        for r in results
        if r.parity_ok and not is_native_candidate_id(r.candidate_id)
    ]
    if not ok:
        return None
    return min(ok, key=lambda r: (r.stats.p50_ns, r.candidate_id))
