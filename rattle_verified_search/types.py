"""Shared dataclasses for Track 4. Frozen wherever the spec wall requires it."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence


class VerifierMode(str, Enum):
    AUTO = "auto"
    RATTLE = "rattle"
    DRY_RUN_CI = "dry-run-ci"


class StrategyFamily(str, Enum):
    SCALAR = "scalar"
    UNROLLED = "unrolled"
    BRANCHLESS = "branchless"
    STRENGTH_REDUCED = "strength_reduced"
    TILED = "tiled"
    FUSED = "fused"
    UNFUSED = "unfused"
    SIMD = "simd"
    NEGATIVE_CONTROL = "negative_control"
    AI_PROPOSED = "ai_proposed"


class SimdIsa(str, Enum):
    NONE = "none"
    AVX2 = "avx2"
    AVX512 = "avx512"


class EntropyClass(str, Enum):
    TILED = "tiled"
    RANDOM = "random"
    SKEWED = "skewed"


@dataclass(frozen=True)
class SpecMetadata:
    """Read-only constants that candidate generators are allowed to see.

    Generators never receive spec source, verifier harness text, or acceptance
    criteria. Weakening the spec is therefore not possible through this API.
    """

    spec_id: str
    description: str
    kernel_name: str
    constants: Mapping[str, int]


@dataclass(frozen=True)
class CandidateMetadata:
    candidate_id: str
    spec_id: str
    strategy_family: StrategyFamily
    transform_tags: tuple[str, ...]
    tile_size: int | None
    simd_isa: SimdIsa
    expected_valid: bool
    source_kind: str = "rattle+c"
    notes: str = ""


@dataclass(frozen=True)
class Candidate:
    metadata: CandidateMetadata
    rattle_kernel: str
    c_kernel: str
    helper_fns: tuple[str, ...] = ()
    rattle_invariants: str | None = None
    rattle_proof: str | None = None
    uses_simd_lib: bool = False
    processor: str | None = None


@dataclass(frozen=True)
class ProposedCandidate:
    name: str
    rattle_source: str
    c_source: str | None
    transform_tags: tuple[str, ...] = ()
    simd_isa: SimdIsa = SimdIsa.NONE
    tile_size: int | None = None
    notes: str = ""


@dataclass(frozen=True)
class SandboxRejection:
    reason: str
    rule: str
    excerpt: str = ""


@dataclass(frozen=True)
class VerifyResult:
    candidate_id: str
    accepted: bool
    mode: VerifierMode
    provenance: str
    reason: str
    executable_path: str | None = None
    executable_sha256: str | None = None
    theorem_ok: bool = False
    verdict_ok: bool = False
    ast_ok: bool = False
    differential_ok: bool = False
    forbidden_hits: tuple[str, ...] = ()
    simulated: bool = False
    oracle_parity_ok: bool = False
    binary_sha256: str | None = None
    verification_scope: str = ""
    rattle_verified: bool = False

    def report_fields(self) -> dict[str, object]:
        """Per-candidate fields written to the JSON/markdown search report."""
        return {
            "candidate_id": self.candidate_id,
            "accepted": self.accepted,
            "theorem_ok": self.theorem_ok,
            "verdict_ok": self.verdict_ok,
            "oracle_parity_ok": self.oracle_parity_ok,
            "binary_sha256": self.binary_sha256 or self.executable_sha256,
            "verification_scope": self.verification_scope,
            "rattle_verified": self.rattle_verified,
            "simulated": self.simulated,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TrialStats:
    p50_ns: float
    p95_ns: float
    mean_ns: float
    ci95_lo_ns: float
    ci95_hi_ns: float
    n_trials: int
    warmup: int
    gb_per_s: float
    mrows_per_s: float
    peak_rss_kb: int
    trials_ns: tuple[float, ...]


@dataclass(frozen=True)
class BenchResult:
    candidate_id: str
    spec_id: str
    stats: TrialStats
    output_sha256: str
    oracle_sha256: str
    parity_ok: bool
    executable_sha256: str
    provenance: str
    workload_signature: Mapping[str, object]
    compiler: str | None = None
    compiler_version: str | None = None
    compiler_flags: tuple[str, ...] = ()
    executable_path: str | None = None


@dataclass(frozen=True)
class WorkloadSignature:
    spec_id: str
    size: int
    selectivity_bucket: str
    null_rate_bucket: str
    entropy_class: EntropyClass
    seed: int

    def as_dict(self) -> dict[str, object]:
        return {
            "spec_id": self.spec_id,
            "size": self.size,
            "selectivity_bucket": self.selectivity_bucket,
            "null_rate_bucket": self.null_rate_bucket,
            "entropy_class": self.entropy_class.value,
        }

    def cache_key(self) -> str:
        """Feature signature used for reuse; seed is excluded so held-out
        workloads with the same shape can hit the cache."""
        return "|".join(
            [
                self.spec_id,
                str(self.size),
                self.selectivity_bucket,
                self.null_rate_bucket,
                self.entropy_class.value,
            ]
        )


@dataclass(frozen=True)
class CacheEntry:
    spec_id: str
    spec_lock_sha256: str
    workload_signature: Mapping[str, object]
    cache_key: str
    winner_candidate_id: str
    strategy_family: str
    transform_tags: Sequence[str]
    executable_sha256: str
    output_sha256: str
    p50_ns: float
    speedup_vs_scalar: float
    provenance: str
    extra: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchReport:
    spec_id: str
    mode: VerifierMode
    provenance: str
    verified: tuple[VerifyResult, ...]
    rejected: tuple[VerifyResult, ...]
    negative_controls_rejected: tuple[str, ...]
    bench: tuple[BenchResult, ...]
    winner: BenchResult | None
    cache_path: str | None
    simulated: bool
    native_compiler: Mapping[str, object] | None = None
