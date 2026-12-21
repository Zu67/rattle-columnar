"""Lightweight Rattle subset AST / syntax gate used by dry-run-ci.

This is NOT a substitute for `rattle theorem`. It exists so the orchestrator,
spec lock, sandbox, and cache paths can be exercised on a VM without the
toolchain, and is always labeled SIMULATED_CI_ONLY.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rattle_verified_search.candidates.contracts import AFFINE_KERNEL_HEADER, REDUCE_KERNEL_HEADER
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.verifier.forbidden import scan_forbidden

_FN = re.compile(r"\b(?:pub\s+)?(?:asm\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_ATTR_TOTAL = re.compile(r"#\[total\]")
_ATTR_NEVER = re.compile(r"#\[never_panics\]")
_CRATE_NEVER = re.compile(r"#!\[never_panics\]")
_REQUIRES = re.compile(r"\brequires\s*\{")
_ENSURES = re.compile(r"\bensures\s*\{")
_INVARIANT = re.compile(r"\b(?:loop-i|loop-i-measure|invariant)\b")


@dataclass(frozen=True)
class AstReport:
    ok: bool
    reasons: tuple[str, ...]
    fn_names: tuple[str, ...]
    has_requires: bool
    has_ensures: bool
    has_never_panics: bool
    forbidden: tuple[str, ...]


def _brace_balance(src: str) -> bool:
    depth = 0
    for ch in src:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def locked_kernel_header(spec_id: str) -> str:
    if spec_id == FILTERED_AFFINE_ID:
        return AFFINE_KERNEL_HEADER
    if spec_id == MASKED_REDUCTION_ID:
        return REDUCE_KERNEL_HEADER
    raise KeyError(spec_id)


def contract_embedded(source: str, spec_id: str) -> bool:
    """Candidate must reproduce the locked requires/ensures block verbatim
    (whitespace-normalized). Weakening the postcondition is rejected."""
    header = locked_kernel_header(spec_id)
    return _normalize(header) in _normalize(source)


def check_rattle_ast(source: str, spec_id: str) -> AstReport:
    reasons: list[str] = []
    forbidden = scan_forbidden(source)
    if forbidden:
        reasons.append(f"forbidden tokens: {forbidden}")
    if not _CRATE_NEVER.search(source):
        reasons.append("missing #![never_panics]")
    if not _ATTR_TOTAL.search(source):
        reasons.append("missing #[total]")
    if not _ATTR_NEVER.search(source):
        reasons.append("missing #[never_panics] on fn")
    if not _REQUIRES.search(source):
        reasons.append("missing requires")
    if not _ENSURES.search(source):
        reasons.append("missing ensures")
    if not _brace_balance(source):
        reasons.append("unbalanced braces")
    if not contract_embedded(source, spec_id):
        reasons.append("locked requires/ensures contract missing or weakened")
    fns = tuple(_FN.findall(source))
    if spec_id == FILTERED_AFFINE_ID and "filtered_affine_project_i64" not in fns:
        reasons.append("missing kernel filtered_affine_project_i64")
    if spec_id == MASKED_REDUCTION_ID and "masked_dot_i64" not in fns:
        reasons.append("missing kernel masked_dot_i64")
    ok = not reasons
    return AstReport(
        ok=ok,
        reasons=tuple(reasons),
        fn_names=fns,
        has_requires=bool(_REQUIRES.search(source)),
        has_ensures=bool(_ENSURES.search(source)),
        has_never_panics=bool(_CRATE_NEVER.search(source)),
        forbidden=forbidden,
    )


def check_invariants_antt(source: str) -> bool:
    return bool(_INVARIANT.search(source))
