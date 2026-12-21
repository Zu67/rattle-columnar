"""Verified multi-variant dispatcher for Track 3 candidates.

Enforces:
  * verified-only execution (unless tests explicitly disable it)
  * spec_sha256 immutability against the on-disk shared AnTT spec
  * host CPUID filtering
  * bit-for-bit SHA-256 parity vs the scalar reference before a winner is cached
  * workload-aware empirical pick, keyed by
    (cpu_signature, kernel, row_count_bucket, selectivity_bucket)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from rattle_hw_dispatch.cpuid import CpuProfile
from rattle_hw_dispatch.metadata import (
    KERNEL_FILTER_PROJECT_REDUCE_I64,
    SPEC_PATH,
    CandidateRecord,
    VerificationStatus,
    sha256_i64_prefix,
    spec_sha256_of_file,
)
from rattle_hw_dispatch.reference import KernelOutput, filter_project_reduce

ROW_COUNT_BUCKETS = (4096, 16384, 65536, 262144, 1048576, 4194304, 16777216)
SELECTIVITY_BUCKETS = (0.01, 0.125, 0.50, 0.90)

Runner = Callable[
    [Sequence[int], Sequence[int], Sequence[int], bytes, int],
    KernelOutput,
]


class DispatchError(Exception):
    """Base class for dispatcher refusals."""


class UnverifiedCandidate(DispatchError):
    pass


class SpecHashMismatch(DispatchError):
    pass


class IsaIneligible(DispatchError):
    pass


class NoEligibleCandidate(DispatchError):
    pass


class ParityMismatch(DispatchError):
    pass


class MissingRunner(DispatchError):
    pass


def row_count_bucket(n: int) -> int:
    if n < 0:
        raise ValueError("row count must be non-negative")
    for b in ROW_COUNT_BUCKETS:
        if n <= b:
            return b
    return ROW_COUNT_BUCKETS[-1]


def selectivity_bucket(sel: float) -> float:
    if sel < 0 or sel > 1:
        raise ValueError("selectivity must be in [0, 1]")
    for b in SELECTIVITY_BUCKETS:
        if sel <= b + 1e-12:
            return b
    return SELECTIVITY_BUCKETS[-1]


def cache_key(cpu: CpuProfile, kernel: str, n: int, sel: float) -> str:
    return "|".join(
        (cpu.signature, kernel, str(row_count_bucket(n)), f"{selectivity_bucket(sel):.3f}")
    )


def _is_x86(cpu: CpuProfile) -> bool:
    return cpu.arch.lower() in {"x86_64", "amd64", "x86-64"}


@dataclass
class DispatchDecision:
    candidate_id: str
    reason: str
    eligible_ids: tuple[str, ...]
    cache_hit: bool
    parity_digest: str
    median_ns: float | None = None


class Dispatcher:
    def __init__(
        self,
        candidates: Sequence[CandidateRecord],
        cpu: CpuProfile,
        expected_spec_sha256: str,
        runners: Mapping[str, Runner] | None = None,
        cache_path: Path | str | None = None,
        require_verified: bool = True,
        scalar_reference_id: str = "fpr_i64.scalar_ref",
        spec_path: Path | str | None = None,
    ) -> None:
        self.candidates = list(candidates)
        self.cpu = cpu
        self.expected_spec_sha256 = expected_spec_sha256.lower()
        self.runners = dict(runners or {})
        self.cache_path = Path(cache_path) if cache_path else None
        self.require_verified = require_verified
        self.scalar_reference_id = scalar_reference_id
        self.spec_path = Path(spec_path) if spec_path is not None else SPEC_PATH
        self._cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text())

    def _persist_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2) + "\n")

    def on_disk_spec_sha256(self) -> str:
        """SHA-256 of specs/Lib.antt (or the injected spec_path) on disk."""
        return spec_sha256_of_file(self.spec_path)

    def check_candidate(self, cand: CandidateRecord) -> None:
        on_disk = self.on_disk_spec_sha256()
        if on_disk != self.expected_spec_sha256:
            raise SpecHashMismatch(
                f"on-disk spec {on_disk} != dispatcher expected {self.expected_spec_sha256}"
            )
        if cand.spec_sha256.lower() != on_disk:
            raise SpecHashMismatch(
                f"{cand.candidate_id}: spec_sha256 {cand.spec_sha256} "
                f"!= on-disk {self.spec_path} digest {on_disk}"
            )
        if self.require_verified and cand.verification_status != VerificationStatus.VERIFIED.value:
            raise UnverifiedCandidate(
                f"{cand.candidate_id}: verification_status={cand.verification_status}"
            )
        if cand.target_isa != "scalar" and not _is_x86(self.cpu):
            raise IsaIneligible(
                f"{cand.candidate_id}: target_isa={cand.target_isa} ineligible on arch {self.cpu.arch}"
            )
        if not self.cpu.has_all(cand.required_cpuid_flags):
            missing = [f for f in cand.required_cpuid_flags if not self.cpu.has(f)]
            raise IsaIneligible(f"{cand.candidate_id}: missing CPUID flags {missing}")

    def is_eligible(self, cand: CandidateRecord) -> bool:
        try:
            self.check_candidate(cand)
            return True
        except DispatchError:
            return False

    def eligible(self, kernel: str = KERNEL_FILTER_PROJECT_REDUCE_I64) -> list[CandidateRecord]:
        return [c for c in self.candidates if c.kernel == kernel and self.is_eligible(c)]

    def _scalar_ref(self) -> CandidateRecord:
        for c in self.candidates:
            if c.candidate_id == self.scalar_reference_id:
                return c
        raise NoEligibleCandidate(f"missing scalar reference {self.scalar_reference_id}")

    def _run(self, cand: CandidateRecord, a, b, c, bv) -> KernelOutput:
        runner = self.runners.get(cand.candidate_id) or self.runners.get(cand.c_symbol)
        if runner is None:
            raise MissingRunner(
                f"no runner registered for {cand.candidate_id} (c_symbol={cand.c_symbol!r}); "
                "refusing silent Python-reference fallback"
            )
        return runner(a, b, c, bytes(bv), cand.unroll_factor)

    def _parity_against_ref(self, cand: CandidateRecord, a, b, c, bv, ref: KernelOutput) -> str:
        got = self._run(cand, a, b, c, bv)
        digest = sha256_i64_prefix(got.values, got.written, got.reduce_sum)
        ref_digest = sha256_i64_prefix(ref.values, ref.written, ref.reduce_sum)
        if digest != ref_digest:
            raise ParityMismatch(
                f"{cand.candidate_id} digest {digest} != scalar ref {ref_digest}"
            )
        return digest

    def select(
        self,
        a: Sequence[int],
        b: Sequence[int],
        c: Sequence[int],
        bv: bytes,
        *,
        kernel: str = KERNEL_FILTER_PROJECT_REDUCE_I64,
        selectivity: float | None = None,
        empirical: bool = True,
        repeats: int = 3,
    ) -> DispatchDecision:
        n = len(a)
        if selectivity is None:
            # Cheap estimate from the reference so cache buckets stay workload-aware
            # without requiring the caller to know the generator's target.
            tmp = filter_project_reduce(list(a), list(b), list(c), bytes(bv))
            selectivity = (tmp.written / n) if n else 0.0
        key = cache_key(self.cpu, kernel, n, selectivity)
        eligible = self.eligible(kernel)
        if not eligible:
            raise NoEligibleCandidate(
                f"no verified CPUID-eligible candidate for kernel={kernel} cpu={self.cpu.signature}"
            )
        eligible_ids = tuple(c.candidate_id for c in eligible)

        cached = self._cache.get(key)
        if cached and cached.get("candidate_id") in set(eligible_ids):
            winner = next(c for c in eligible if c.candidate_id == cached["candidate_id"])
            ref = filter_project_reduce(list(a), list(b), list(c), bytes(bv))
            digest = self._parity_against_ref(winner, a, b, c, bv, ref)
            if digest != cached.get("parity_digest"):
                # Stale cache entry: drop and re-measure.
                self._cache.pop(key, None)
            else:
                return DispatchDecision(
                    candidate_id=winner.candidate_id,
                    reason="cache_hit",
                    eligible_ids=eligible_ids,
                    cache_hit=True,
                    parity_digest=digest,
                    median_ns=cached.get("median_ns"),
                )

        ref_cand = self._scalar_ref()
        if not self.is_eligible(ref_cand) and ref_cand.candidate_id not in eligible_ids:
            # Scalar ref must itself be verified; otherwise there is no parity anchor.
            raise UnverifiedCandidate("scalar reference is not eligible; refusing dispatch")
        ref = filter_project_reduce(list(a), list(b), list(c), bytes(bv))

        timed: list[tuple[float, CandidateRecord, str]] = []
        for cand in eligible:
            digest = self._parity_against_ref(cand, a, b, c, bv, ref)
            if not empirical:
                timed.append((0.0, cand, digest))
                continue
            samples = []
            for _ in range(max(1, repeats)):
                t0 = time.perf_counter_ns()
                self._run(cand, a, b, c, bv)
                samples.append(time.perf_counter_ns() - t0)
            samples.sort()
            med = float(samples[len(samples) // 2])
            timed.append((med, cand, digest))

        if not timed:
            raise NoEligibleCandidate("all eligible candidates failed parity")
        timed.sort(key=lambda t: (t[0], t[1].candidate_id))
        med, winner, digest = timed[0]
        self._cache[key] = {
            "candidate_id": winner.candidate_id,
            "parity_digest": digest,
            "median_ns": med,
            "cpu_signature": self.cpu.signature,
            "kernel": kernel,
            "row_count_bucket": row_count_bucket(n),
            "selectivity_bucket": selectivity_bucket(selectivity),
        }
        self._persist_cache()
        return DispatchDecision(
            candidate_id=winner.candidate_id,
            reason="empirical_min" if empirical else "first_eligible_with_parity",
            eligible_ids=eligible_ids,
            cache_hit=False,
            parity_digest=digest,
            median_ns=med if empirical else None,
        )
