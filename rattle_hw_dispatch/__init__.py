"""Track 3: hardware-specific optimization and multi-implementation dispatch.

This package is strictly additive. It does not import or modify phase1/,
phase2/, phase3/, rattle_simd_lib/, rattle_simd_compress/, or rattle_simd_perf/.
"""

from rattle_hw_dispatch.metadata import (
    KERNEL_FILTER_PROJECT_REDUCE_I64,
    TARGET_ISAS,
    CandidateRecord,
    VerificationStatus,
    load_manifest,
    spec_sha256_of_file,
)

__all__ = [
    "KERNEL_FILTER_PROJECT_REDUCE_I64",
    "TARGET_ISAS",
    "CandidateRecord",
    "VerificationStatus",
    "load_manifest",
    "spec_sha256_of_file",
]
