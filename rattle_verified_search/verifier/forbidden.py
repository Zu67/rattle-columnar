"""Reject axiom / admit / unsafe / --unproved / unproved .so shortcuts."""

from __future__ import annotations

import re
from pathlib import Path

from rattle_verified_search import FORBIDDEN_PROOF_SHORTCUTS

_WORD = re.compile(
    r"(?i)(?<![A-Za-z0-9_])("
    + "|".join(re.escape(t) for t in FORBIDDEN_PROOF_SHORTCUTS)
    + r")(?![A-Za-z0-9_])"
)

# `#[unsafe(no_mangle)]` is an FFI .so shortcut and is disallowed in this track.
_UNSAFE_ATTR = re.compile(r"#\s*\[\s*unsafe\b")
_SO_LINK = re.compile(r"(?i)\.so\b|--image\b|extern\s+\"C\"")


def scan_forbidden(source: str) -> tuple[str, ...]:
    hits: list[str] = []
    stripped_lines = []
    for line in source.splitlines():
        code = line.split("//", 1)[0].split("--", 1)[0]
        stripped_lines.append(code)
        if _UNSAFE_ATTR.search(code):
            hits.append("unsafe")
        if _SO_LINK.search(code):
            hits.append("unproved_so_or_extern_c")
    blob = "\n".join(stripped_lines)
    for m in _WORD.finditer(blob):
        hits.append(m.group(1).lower())
    # Preserve order, unique
    seen: set[str] = set()
    out: list[str] = []
    for h in hits:
        if h not in seen:
            seen.add(h)
            out.append(h)
    return tuple(out)


def scan_files(paths: list[Path]) -> dict[str, tuple[str, ...]]:
    found: dict[str, tuple[str, ...]] = {}
    for p in paths:
        hits = scan_forbidden(p.read_text(encoding="utf-8"))
        if hits:
            found[str(p)] = hits
    return found
