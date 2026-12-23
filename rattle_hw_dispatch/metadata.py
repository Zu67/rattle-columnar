"""Track 4 coordination schema for hardware-dispatch candidates.

Every candidate that implements the shared Level-5 spec
`rattle_hw_dispatch/candidates/specs/Lib.antt` carries the same `spec_sha256`.
The dispatcher hashes that file on disk during dispatch and refuses to run
if the digest differs from the manifest (spec immutability).

Trusted Computing Base (not in the Rattle proof):
  * Python dispatcher (`dispatcher.py`) and this schema
  * Native CPUID+XGETBV probe (`cpuid_probe.c`)
  * C microbenchmark kernels (always `unverified_c_baseline`; never `verified`)
  * OS/kernel, compiler, libc, and the physical CPU
  * The host `rattle` binary, only when `verification_status=verified`

`VerificationStatus.VERIFIED` is reserved for proved Rattle `.rt`/`.antt`
artifacts that actually execute (theorem + verdict harness_exit==0).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
CANDIDATES_DIR = HERE / "candidates"
SPEC_PATH = CANDIDATES_DIR / "specs" / "Lib.antt"
MANIFEST_PATH = HERE / "candidates_manifest.json"

KERNEL_FILTER_PROJECT_REDUCE_I64 = "filter_project_reduce_i64"

TARGET_ISAS = (
    "scalar",
    "avx2",
    "avx512f",
    "avx512vl_bw_dq",
    "avx512_vbmi2",
)

FUSION_STRATEGIES = (
    "none",
    "filter_project",
    "filter_project_reduce",
    "tiled_l1",
)

REQUIRED_CPUID_BY_ISA: dict[str, tuple[str, ...]] = {
    "scalar": (),
    "avx2": ("avx2",),
    "avx512f": ("avx512f", "avx512bw"),
    "avx512vl_bw_dq": ("avx512f", "avx512vl", "avx512bw", "avx512dq"),
    "avx512_vbmi2": ("avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2"),
}


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    PENDING_HOST_RATTLE = "pending_host_rattle"
    UNVERIFIED = "unverified"
    UNVERIFIED_C_BASELINE = "unverified_c_baseline"
    FAILED = "failed"


TRUSTED_COMPUTING_BASE: tuple[str, ...] = (
    "Python dispatcher (rattle_hw_dispatch/dispatcher.py)",
    "Native CPUID+XGETBV probe (rattle_hw_dispatch/cpuid_probe.c)",
    "C microbenchmark kernels (unverified_c_baseline; not proved)",
    "OS/kernel, compiler, libc, and the physical CPU",
    "Host rattle binary (only when verification_status=verified)",
)


def spec_sha256_of_file(path: Path | str | None = None) -> str:
    """SHA-256 of the shared AnTT spec. Empty file / missing path is an error."""
    p = Path(path) if path is not None else SPEC_PATH
    data = p.read_bytes()
    if not data:
        raise ValueError(f"spec file is empty: {p}")
    return hashlib.sha256(data).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_i64_prefix(values: Sequence[int], written: int, reduce_sum: int) -> str:
    """Bit-for-bit fingerprint of a kernel's compact prefix + wrapping sum."""
    h = hashlib.sha256()
    h.update(int(written).to_bytes(8, "little", signed=False))
    h.update(int(reduce_sum).to_bytes(8, "little", signed=True))
    for v in values[: int(written)]:
        h.update(int(v).to_bytes(8, "little", signed=True))
    return h.hexdigest()


@dataclass(frozen=True)
class CandidateRecord:
    """One mathematically-equivalent implementation of the shared kernel spec."""

    candidate_id: str
    kernel: str
    target_isa: str
    required_cpuid_flags: tuple[str, ...]
    alignment_bytes: int
    unroll_factor: int
    fusion_strategy: str
    branchless: bool
    bounds_check_eliminated: bool
    null_check_eliminated: bool
    spec_sha256: str
    source_paths: tuple[str, ...]
    proof_paths: tuple[str, ...]
    verification_status: str
    c_symbol: str = ""
    notes: str = ""
    c_kernel_status: str = VerificationStatus.UNVERIFIED_C_BASELINE.value

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id must be non-empty")
        if self.kernel != KERNEL_FILTER_PROJECT_REDUCE_I64:
            raise ValueError(f"unsupported kernel {self.kernel!r}")
        if self.target_isa not in TARGET_ISAS:
            raise ValueError(f"unsupported target_isa {self.target_isa!r}")
        if self.fusion_strategy not in FUSION_STRATEGIES:
            raise ValueError(f"unsupported fusion_strategy {self.fusion_strategy!r}")
        if self.alignment_bytes < 1 or (self.alignment_bytes & (self.alignment_bytes - 1)) != 0:
            raise ValueError("alignment_bytes must be a positive power of two")
        if self.unroll_factor < 1:
            raise ValueError("unroll_factor must be >= 1")
        if len(self.spec_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.spec_sha256):
            raise ValueError("spec_sha256 must be a lowercase 64-char hex digest")
        if self.verification_status not in {s.value for s in VerificationStatus}:
            raise ValueError(f"unknown verification_status {self.verification_status!r}")
        if self.verification_status == VerificationStatus.UNVERIFIED_C_BASELINE.value:
            raise ValueError(
                f"{self.candidate_id}: verification_status cannot be unverified_c_baseline; "
                "that status is reserved for the C TCB field c_kernel_status"
            )
        if self.c_kernel_status != VerificationStatus.UNVERIFIED_C_BASELINE.value:
            raise ValueError(
                f"{self.candidate_id}: C kernels are TCB and must stay unverified_c_baseline "
                f"(got {self.c_kernel_status!r})"
            )
        expected_flags = REQUIRED_CPUID_BY_ISA[self.target_isa]
        if tuple(self.required_cpuid_flags) != expected_flags:
            raise ValueError(
                f"{self.candidate_id}: required_cpuid_flags {self.required_cpuid_flags} "
                f"!= canonical {expected_flags} for isa {self.target_isa}"
            )

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["required_cpuid_flags"] = list(self.required_cpuid_flags)
        d["source_paths"] = list(self.source_paths)
        d["proof_paths"] = list(self.proof_paths)
        return d

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> "CandidateRecord":
        return cls(
            candidate_id=str(raw["candidate_id"]),
            kernel=str(raw["kernel"]),
            target_isa=str(raw["target_isa"]),
            required_cpuid_flags=tuple(str(x) for x in raw.get("required_cpuid_flags", ())),
            alignment_bytes=int(raw["alignment_bytes"]),
            unroll_factor=int(raw["unroll_factor"]),
            fusion_strategy=str(raw["fusion_strategy"]),
            branchless=bool(raw["branchless"]),
            bounds_check_eliminated=bool(raw["bounds_check_eliminated"]),
            null_check_eliminated=bool(raw["null_check_eliminated"]),
            spec_sha256=str(raw["spec_sha256"]),
            source_paths=tuple(str(x) for x in raw.get("source_paths", ())),
            proof_paths=tuple(str(x) for x in raw.get("proof_paths", ())),
            verification_status=str(raw["verification_status"]),
            c_symbol=str(raw.get("c_symbol", "")),
            notes=str(raw.get("notes", "")),
            c_kernel_status=str(
                raw.get("c_kernel_status", VerificationStatus.UNVERIFIED_C_BASELINE.value)
            ),
        )


def load_manifest(path: Path | str | None = None) -> list[CandidateRecord]:
    p = Path(path) if path is not None else MANIFEST_PATH
    payload = json.loads(p.read_text())
    records = [CandidateRecord.from_json(item) for item in payload["candidates"]]
    ids = [r.candidate_id for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate_id in manifest")
    return records


def artifact_sha256_map(paths: Iterable[Path | str]) -> dict[str, str]:
    repo = HERE.parent
    out: dict[str, str] = {}
    for item in paths:
        p = Path(item)
        if not p.is_file():
            continue
        resolved = p.resolve()
        try:
            key = str(resolved.relative_to(repo))
        except ValueError:
            key = str(p)
        out[key] = sha256_bytes(resolved.read_bytes())
    return out


def dump_manifest(
    records: Iterable[CandidateRecord],
    path: Path | str | None = None,
    *,
    artifact_sha256: Mapping[str, str] | None = None,
) -> None:
    p = Path(path) if path is not None else MANIFEST_PATH
    recs = list(records)
    spec_hash = recs[0].spec_sha256 if recs else ""
    body = {
        "schema_version": 1,
        "kernel": KERNEL_FILTER_PROJECT_REDUCE_I64,
        "spec_path": "rattle_hw_dispatch/candidates/specs/Lib.antt",
        "spec_sha256": spec_hash,
        "tcb": list(TRUSTED_COMPUTING_BASE),
        "artifact_sha256": dict(artifact_sha256 or {}),
        "candidates": [r.to_json() for r in recs],
    }
    p.write_text(json.dumps(body, indent=2) + "\n")


def default_candidates(spec_hash: str, verification_status: str) -> list[CandidateRecord]:
    """Canonical Track 3 library. Status is injected so host-box rattle can flip it."""
    st = verification_status
    specs = ("rattle_hw_dispatch/candidates/specs/Lib.antt",)
    proofs_common = (
        "rattle_hw_dispatch/candidates/proofs/Lib.antt",
        "rattle_hw_dispatch/candidates/proofs/Invariants.antt",
    )
    return [
        CandidateRecord(
            candidate_id="fpr_i64.scalar_ref",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=8,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=False,
            bounds_check_eliminated=False,
            null_check_eliminated=False,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/scalar_ref.rt",) + specs,
            proof_paths=("rattle_hw_dispatch/candidates/scalar_ref.antt",) + proofs_common,
            verification_status=st,
            c_symbol="scalar_ref",
            notes="Readable scalar reference with per-row bounds/null checks.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.scalar_bounds_checked",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=8,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=False,
            bounds_check_eliminated=False,
            null_check_eliminated=False,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/bounds_elim.rt",) + specs,
            proof_paths=("rattle_hw_dispatch/candidates/bounds_elim.antt",) + proofs_common,
            verification_status=st,
            c_symbol="scalar_bounds_checked",
            notes="Runtime pointer/length/bitmap checks every call and row.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.scalar_bounds_elim",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=8,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=False,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/bounds_elim.rt",) + specs,
            proof_paths=("rattle_hw_dispatch/candidates/bounds_elim.antt",) + proofs_common,
            verification_status=st,
            c_symbol="scalar_bounds_elim",
            notes="Requires-proven lengths; no per-row bounds or null re-checks.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.branchless",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=8,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=True,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/branchless.rt",) + specs,
            proof_paths=("rattle_hw_dispatch/candidates/branchless.antt",) + proofs_common,
            verification_status=st,
            c_symbol="branchless",
            notes="Bitmask / CMOV arithmetic; zero data-dependent inner-loop branches.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.fused_unroll2",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=8,
            unroll_factor=2,
            fusion_strategy="filter_project_reduce",
            branchless=True,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/fused_unroll.rt",) + specs,
            proof_paths=("rattle_hw_dispatch/candidates/fused_unroll.antt",) + proofs_common,
            verification_status=st,
            c_symbol="fused_unroll2",
            notes="2x unrolled single-pass fused filter+project+reduce.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.fused_unroll4",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=8,
            unroll_factor=4,
            fusion_strategy="filter_project_reduce",
            branchless=True,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/fused_unroll.rt",) + specs,
            proof_paths=("rattle_hw_dispatch/candidates/fused_unroll.antt",) + proofs_common,
            verification_status=st,
            c_symbol="fused_unroll4",
            notes="4x unrolled single-pass fused filter+project+reduce.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.aligned_tiled",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=64,
            unroll_factor=1,
            fusion_strategy="tiled_l1",
            branchless=False,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/aligned_tiled.rt",) + specs,
            proof_paths=("rattle_hw_dispatch/candidates/aligned_tiled.antt",) + proofs_common,
            verification_status=st,
            c_symbol="aligned_tiled",
            notes="64-byte aligned L1-resident 512-row tiles with prefetch.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.unaligned_untiled",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="scalar",
            required_cpuid_flags=(),
            alignment_bytes=8,
            unroll_factor=1,
            fusion_strategy="none",
            branchless=False,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/aligned_tiled.rt",) + specs,
            proof_paths=("rattle_hw_dispatch/candidates/aligned_tiled.antt",) + proofs_common,
            verification_status=st,
            c_symbol="unaligned_untiled",
            notes="Unaligned pointers, no tiling/prefetch (alignment contrast).",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.avx2",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="avx2",
            required_cpuid_flags=("avx2",),
            alignment_bytes=32,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=True,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/avx2.rt",) + specs,
            proof_paths=(
                "rattle_hw_dispatch/candidates/avx2.antt",
                "rattle_hw_dispatch/candidates/proofs/PredTileAvx2.antt",
            )
            + proofs_common,
            verification_status=st,
            c_symbol="avx2",
            notes="Pure VEX AVX2 4×i64 vmovdqu/vpand/vpcmpgtq + vmovmskpd + ctz compact.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.avx512f",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="avx512f",
            required_cpuid_flags=("avx512f", "avx512bw"),
            alignment_bytes=64,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=True,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/avx512.rt",) + specs,
            proof_paths=(
                "rattle_hw_dispatch/candidates/avx512.antt",
                "rattle_hw_dispatch/candidates/proofs/PredTileAvx512.antt",
            )
            + proofs_common,
            verification_status=st,
            c_symbol="avx512f",
            notes=(
                "Proved Rattle AVX-512 tile uses kandq/kmovq (the only k-mask ops this Rattle "
                "release models), which are AVX-512BW, so avx512f + avx512bw are required. "
                "The C hw_avx512f baseline uses kmovw (AVX-512F only)."
            ),
        ),
        CandidateRecord(
            candidate_id="fpr_i64.avx512vl_bw_dq",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="avx512vl_bw_dq",
            required_cpuid_flags=("avx512f", "avx512vl", "avx512bw", "avx512dq"),
            alignment_bytes=64,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=True,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/avx512.rt",) + specs,
            proof_paths=(
                "rattle_hw_dispatch/candidates/avx512.antt",
                "rattle_hw_dispatch/candidates/proofs/PredTileAvx512.antt",
            )
            + proofs_common,
            verification_status=st,
            c_symbol="avx512vl_bw_dq",
            notes="Same kernel compiled with -mavx512vl -mavx512bw -mavx512dq.",
        ),
        CandidateRecord(
            candidate_id="fpr_i64.avx512_vbmi2",
            kernel=KERNEL_FILTER_PROJECT_REDUCE_I64,
            target_isa="avx512_vbmi2",
            required_cpuid_flags=("avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512_vbmi2"),
            alignment_bytes=64,
            unroll_factor=1,
            fusion_strategy="filter_project_reduce",
            branchless=True,
            bounds_check_eliminated=True,
            null_check_eliminated=True,
            spec_sha256=spec_hash,
            source_paths=("rattle_hw_dispatch/candidates/avx512.rt",) + specs,
            proof_paths=(
                "rattle_hw_dispatch/candidates/avx512.antt",
                "rattle_hw_dispatch/candidates/proofs/PredTileAvx512.antt",
            )
            + proofs_common,
            verification_status=st,
            c_symbol="avx512_vbmi2",
            notes="Matches Rattle processor x86-64-v4+vbmi2+vnni+vpopcntdq.",
        ),
    ]
