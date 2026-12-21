"""Honest proof-level and SIMD-scope labels for Track-1 Rattle workers.

The scalar and SIMD `.rt` crates are verified at **Level 3**: memory-safety and
termination (`rattle theorem` + `rattle verdict -O3`). That is **not**
Level-5 functional equivalence to the locked Python oracle; bit-for-bit
parity is checked empirically by the harness, not by the proof.
"""

from __future__ import annotations

PROOF_LEVEL = "level-3-memory-safety-and-termination"
PROOF_LEVEL_NOTE = (
    "Rattle proofs establish memory-safety and termination (Level 3). "
    "They do not prove functional equivalence to the Track-1 oracle."
)

# Which SIMD-crate workloads actually emit SIMD instructions vs a scalar body.
# W1: 8-lane AVX-512 Horner (`vpmullq` / `vpaddq`).
# W2: `vpcompressq` compact + scalar per-lane validity mask.
# W3: SIMD mul/add/cmp, scalar lane select (partial).
# W4–W6: scalar loops in the SIMD crate (no SIMD instructions).
SIMD_SCOPE = {
    "W1_numerical": "simd",
    "W2_filter": "partial_simd",
    "W3_cond_arith": "partial_simd",
    "W4_reduction": "scalar",
    "W5_bitmanip": "scalar",
    "W6_compressed": "scalar",
}

MANIFEST_NAME = "proof_manifest.json"
