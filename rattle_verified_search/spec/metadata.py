"""Read-only spec metadata visible to candidate generators.

This module is itself hashed into SpecLock. Generators may read constants
here; they cannot obtain spec source, harness text, or acceptance criteria
through this API.
"""

from __future__ import annotations

from rattle_verified_search.types import SpecMetadata

FILTERED_AFFINE_ID = "filtered_affine_v1"
MASKED_REDUCTION_ID = "masked_reduction_v1"

# Canonical query constants matching rattle-columnar Phase 1/2/3:
#   SELECT (a * 3 + b) WHERE a > 100 AND b IS NOT NULL AND c < 500
A_LO = 100
C_HI = 500
AFFINE_SCALE = 3

# Masked reduction: contribute a[i]*b[i] iff both valid and (flags[i] & SELECT_BIT) != 0.
SELECT_BIT = 1

SPEC_CATALOG: dict[str, SpecMetadata] = {
    FILTERED_AFFINE_ID: SpecMetadata(
        spec_id=FILTERED_AFFINE_ID,
        description=(
            "Filtered overflow-safe affine projection: "
            "SELECT (a * 3 + b) WHERE a > 100 AND b IS NOT NULL AND c < 500. "
            "Output is compacted in input order; out_valid[k]==1 iff the k-th "
            "compacted row's a*3+b did not overflow i64 (ANSI / poisoned-NULL immune)."
        ),
        kernel_name="filtered_affine_project_i64",
        constants={
            "a_lo": A_LO,
            "c_hi": C_HI,
            "scale": AFFINE_SCALE,
        },
    ),
    MASKED_REDUCTION_ID: SpecMetadata(
        spec_id=MASKED_REDUCTION_ID,
        description=(
            "Conditional masked i64 dot-product: acc += a[i]*b[i] for rows where "
            "a and b are valid (Arrow LSB-first bitmaps) and (flags[i] & 1) != 0. "
            "Returns wrapping accumulator plus a sticky overflow flag."
        ),
        kernel_name="masked_dot_i64",
        constants={
            "select_bit": SELECT_BIT,
        },
    ),
}


def spec_metadata(spec_id: str) -> SpecMetadata:
    try:
        return SPEC_CATALOG[spec_id]
    except KeyError as exc:
        raise KeyError(f"unknown spec_id {spec_id!r}; known={sorted(SPEC_CATALOG)}") from exc


def all_spec_ids() -> tuple[str, ...]:
    return tuple(SPEC_CATALOG)
