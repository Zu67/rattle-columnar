"""Track 4 — Verified Automatic Optimization Search.

A bounded, deterministic prototype that searches over mathematically equivalent
Rattle candidate implementations of locked columnar kernels, admits only those
that pass `rattle theorem` + `rattle verdict -O3` (or a clearly labeled
`SIMULATED_CI_ONLY` dry-run gate), and caches the winning verified strategy.

Nothing in this package may weaken, rewrite, or bypass the immutable spec wall.
"""

from __future__ import annotations

import os

__version__ = "0.1.0"

PACKAGE_ROOT = __file__.rsplit("/", 1)[0]
SPEC_ROOT = f"{PACKAGE_ROOT}/spec"

# Dry-run C-twin differential is NEVER a stand-in for Rattle source verification.
VERIFICATION_SCOPE_C_TWIN = "c_twin_only"
VERIFICATION_SCOPE_RATTLE = "rattle_source"


def default_thread_count() -> int:
    """Live rattle `--threads` default: cap at 4, never exceed available CPUs."""
    return min(4, os.cpu_count() or 1)

SIMULATED_CI_LABEL = "SIMULATED_CI_ONLY"
RATTLE_VERDICT_LABEL = "RATTLE_VERDICT"

FORBIDDEN_PROOF_SHORTCUTS = (
    "axiom",
    "admit",
    "sorry",
    "postulate",
    "unsafe",
    "trusted",
    "--unproved",
    "unproved",
)
