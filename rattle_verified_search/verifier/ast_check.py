"""Lightweight Rattle subset AST / syntax gate used by dry-run-ci and live rattle.

This is NOT a substitute for `rattle theorem`. It exists so the orchestrator,
spec lock, sandbox, and cache paths can be exercised on a VM without the
toolchain, and is always labeled SIMULATED_CI_ONLY when used as the sole gate.

Comment stripping is mandatory: a locked `requires`/`ensures` block hidden
inside `/* ... */` or `// ...` MUST NOT count as embedding the contract.
The locked clauses must be attached directly to the kernel function
declaration, not floating elsewhere in the file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rattle_verified_search.candidates.contracts import AFFINE_KERNEL_HEADER, REDUCE_KERNEL_HEADER
from rattle_verified_search.spec.lock import spec_root
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.verifier.forbidden import scan_forbidden

_FN = re.compile(r"\b(?:pub\s+)?(?:asm\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_ATTR_TOTAL = re.compile(r"#\[total\]")
_ATTR_NEVER = re.compile(r"#\[never_panics\]")
_CRATE_NEVER = re.compile(r"#!\[never_panics\]")
_REQUIRES = re.compile(r"\brequires\s*\{")
_ENSURES = re.compile(r"\bensures\s*\{")
_INVARIANT = re.compile(r"\b(?:loop-i|loop-i-measure|invariant)\b")

_KERNEL_NAMES = {
    FILTERED_AFFINE_ID: "filtered_affine_project_i64",
    MASKED_REDUCTION_ID: "masked_dot_i64",
}


@dataclass(frozen=True)
class AstReport:
    ok: bool
    reasons: tuple[str, ...]
    fn_names: tuple[str, ...]
    has_requires: bool
    has_ensures: bool
    has_never_panics: bool
    forbidden: tuple[str, ...]


def strip_rattle_comments(src: str) -> str:
    """Strip nested `/* ... */` block comments and `// ...` line comments.

    Rattle block comments nest (`/* /* inner */ outer */`). A depth-counting
    scanner is required: a naive first-`*/` stripper would leave `outer */`
    (or a hidden locked `ensures`) in the token stream. String literals are
    preserved so a `//` inside quotes is not treated as a comment. Comments
    are replaced with a space (newlines kept) to avoid accidental token glue.
    """
    out: list[str] = []
    i = 0
    n = len(src)
    in_str = False
    block_depth = 0
    while i < n:
        if block_depth > 0:
            if src.startswith("/*", i):
                block_depth += 1
                i += 2
                continue
            if src.startswith("*/", i):
                block_depth -= 1
                i += 2
                if block_depth == 0:
                    out.append(" ")
                continue
            if src[i] == "\n":
                out.append("\n")
            i += 1
            continue
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            block_depth = 1
            i += 2
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j < 0:
                out.append(" ")
                break
            out.append("\n")
            i = j + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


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


def _skip_balanced_brace(src: str, open_idx: int) -> int | None:
    if open_idx >= len(src) or src[open_idx] != "{":
        return None
    depth = 0
    i = open_idx
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _skip_balanced_paren(src: str, open_idx: int) -> int | None:
    if open_idx >= len(src) or src[open_idx] != "(":
        return None
    depth = 0
    i = open_idx
    while i < len(src):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def locked_kernel_header(spec_id: str) -> str:
    if spec_id == FILTERED_AFFINE_ID:
        return AFFINE_KERNEL_HEADER
    if spec_id == MASKED_REDUCTION_ID:
        return REDUCE_KERNEL_HEADER
    raise KeyError(spec_id)


def extract_kernel_declaration(source: str, spec_id: str) -> str | None:
    """Return the kernel's attributes + signature + requires/ensures (no body).

    Operates on comment-stripped source. Returns None if the kernel fn cannot
    be found or its header cannot be parsed.
    """
    stripped = strip_rattle_comments(source)
    name = _KERNEL_NAMES[spec_id]
    m = re.search(
        rf"((?:#\[[^\]]+\]\s*)*)(?:pub\s+)?fn\s+{re.escape(name)}\s*\(",
        stripped,
    )
    if not m:
        return None
    paren = m.end() - 1
    after_args = _skip_balanced_paren(stripped, paren)
    if after_args is None:
        return None
    i = after_args
    # Skip an optional `-> Type` (Type may contain `(tuples)` / `[slices]`).
    while i < len(stripped) and stripped[i].isspace():
        i += 1
    if stripped.startswith("->", i):
        i += 2
        depth_paren = depth_brack = 0
        while i < len(stripped):
            if stripped.startswith("requires", i) or stripped.startswith("ensures", i):
                break
            ch = stripped[i]
            if ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren -= 1
            elif ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack -= 1
            elif ch == "{" and depth_paren == 0 and depth_brack == 0:
                break
            i += 1
    while True:
        while i < len(stripped) and stripped[i].isspace():
            i += 1
        if stripped.startswith("requires", i) or stripped.startswith("ensures", i):
            brace = stripped.find("{", i)
            if brace < 0:
                return None
            end = _skip_balanced_brace(stripped, brace)
            if end is None:
                return None
            i = end
            continue
        break
    return stripped[m.start() : i]


def _extract_clause_blocks(text: str) -> tuple[str | None, str | None]:
    req = ens = None
    for label, dest in (("requires", "req"), ("ensures", "ens")):
        m = re.search(rf"\b{label}\s*\{{", text)
        if not m:
            continue
        start = text.find("{", m.start())
        end = _skip_balanced_brace(text, start)
        if end is None:
            continue
        block = text[m.start() : end]
        if dest == "req":
            req = block
        else:
            ens = block
    return req, ens


def locked_contract_clauses(spec_id: str, root: str | Path | None = None) -> tuple[str, str]:
    """requires/ensures blocks from the locked spec/*/contract.txt files."""
    base = spec_root(root)
    if spec_id == FILTERED_AFFINE_ID:
        path = base / "filtered_affine" / "contract.txt"
    elif spec_id == MASKED_REDUCTION_ID:
        path = base / "masked_reduction" / "contract.txt"
    else:
        raise KeyError(spec_id)
    text = path.read_text(encoding="utf-8")
    req, ens = _extract_clause_blocks(text)
    if not req or not ens:
        raise ValueError(f"{path} missing requires/ensures clauses")
    return req, ens


def contract_embedded(source: str, spec_id: str, *, spec_root_override: Path | None = None) -> bool:
    """Candidate must reproduce the locked requires/ensures block verbatim
    (whitespace-normalized) ON THE KERNEL FUNCTION DECLARATION.

    Comment-hidden copies and floating copies elsewhere in the file do not
    count. Weakening the postcondition is rejected.
    """
    stripped = strip_rattle_comments(source)
    decl = extract_kernel_declaration(stripped, spec_id)
    if not decl:
        return False
    header = locked_kernel_header(spec_id)
    hdr_req, hdr_ens = _extract_clause_blocks(header)
    if not hdr_req or not hdr_ens:
        return False
    if _normalize(hdr_req) not in _normalize(decl):
        return False
    if _normalize(hdr_ens) not in _normalize(decl):
        return False
    try:
        txt_req, txt_ens = locked_contract_clauses(spec_id, spec_root_override)
    except (OSError, ValueError, KeyError):
        txt_req = txt_ens = None
    if txt_req and _normalize(txt_req) not in _normalize(decl):
        return False
    if txt_ens and _normalize(txt_ens) not in _normalize(decl):
        return False
    return True


def check_rattle_ast(source: str, spec_id: str, *, spec_root_override: Path | None = None) -> AstReport:
    reasons: list[str] = []
    stripped = strip_rattle_comments(source)
    forbidden = scan_forbidden(stripped)
    if forbidden:
        reasons.append(f"forbidden tokens: {forbidden}")
    if not _CRATE_NEVER.search(stripped):
        reasons.append("missing #![never_panics]")
    if not _ATTR_TOTAL.search(stripped):
        reasons.append("missing #[total]")
    if not _ATTR_NEVER.search(stripped):
        reasons.append("missing #[never_panics] on fn")
    if not _brace_balance(stripped):
        reasons.append("unbalanced braces")
    decl = extract_kernel_declaration(stripped, spec_id)
    if decl is None:
        reasons.append("kernel function declaration not found")
        has_requires = has_ensures = False
    else:
        n_req = len(_REQUIRES.findall(decl))
        n_ens = len(_ENSURES.findall(decl))
        has_requires = n_req == 1
        has_ensures = n_ens == 1
        if n_req != 1:
            reasons.append(
                f"expected exactly one requires on kernel function, found {n_req}"
            )
        if n_ens != 1:
            reasons.append(
                f"expected exactly one ensures on kernel function, found {n_ens} "
                "(a second ensures { ⊤ } is rejected)"
            )
        # A floating `requires`/`ensures` elsewhere must not satisfy the gate.
        if _REQUIRES.search(stripped) and not has_requires:
            reasons.append("requires clause is not attached to the kernel function")
        if _ENSURES.search(stripped) and not has_ensures:
            reasons.append("ensures clause is not attached to the kernel function")
    if not contract_embedded(source, spec_id, spec_root_override=spec_root_override):
        reasons.append("locked requires/ensures contract missing or weakened")
    fns = tuple(_FN.findall(stripped))
    kernel_name = _KERNEL_NAMES[spec_id]
    n_kernel = sum(1 for n in fns if n == kernel_name)
    if n_kernel > 1:
        reasons.append(
            f"duplicate kernel {kernel_name} definitions ({n_kernel}); "
            "a locked copy followed by a weakened copy is rejected"
        )
    if spec_id == FILTERED_AFFINE_ID and "filtered_affine_project_i64" not in fns:
        reasons.append("missing kernel filtered_affine_project_i64")
    if spec_id == MASKED_REDUCTION_ID and "masked_dot_i64" not in fns:
        reasons.append("missing kernel masked_dot_i64")
    ok = not reasons
    return AstReport(
        ok=ok,
        reasons=tuple(reasons),
        fn_names=fns,
        has_requires=has_requires if decl is not None else bool(_REQUIRES.search(stripped)),
        has_ensures=has_ensures if decl is not None else bool(_ENSURES.search(stripped)),
        has_never_panics=bool(_CRATE_NEVER.search(stripped)),
        forbidden=forbidden,
    )


def check_invariants_antt(source: str) -> bool:
    return bool(_INVARIANT.search(source))
