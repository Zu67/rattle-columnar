"""Cryptographic SHA-256 SpecLock.

The lock pins every byte of the immutable spec, the verifier contract harness,
AnTT postconditions, loop-invariant templates, acceptance criteria, and the
canonical `requires`/`ensures` text that candidate kernels MUST reproduce.

Candidate generators receive only `SpecMetadata`. They cannot open these files
for write through any public API, and the verifier / benchmark runners call
`verify_spec_integrity()` before doing any work.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from rattle_verified_search import PACKAGE_ROOT, SPEC_ROOT

LOCK_FILENAME = "spec_lock.json"
HASH_ALG = "sha256"

# Paths relative to spec/ that form the immutable wall.
SPEC_LOCKED_RELPATHS: tuple[str, ...] = (
    "metadata.py",
    "filtered_affine/spec.rt",
    "filtered_affine/specs.antt",
    "filtered_affine/invariants.antt",
    "filtered_affine/harness.rt",
    "filtered_affine/c_harness.c",
    "filtered_affine/acceptance.json",
    "filtered_affine/contract.txt",
    "masked_reduction/spec.rt",
    "masked_reduction/specs.antt",
    "masked_reduction/invariants.antt",
    "masked_reduction/harness.rt",
    "masked_reduction/c_harness.c",
    "masked_reduction/acceptance.json",
    "masked_reduction/contract.txt",
)

# Proof/contract/oracle generators live next to spec/ and are also locked, so a
# drifted AnTT proof template or Python oracle cannot silently retarget the wall.
PACKAGE_LOCKED_RELPATHS: tuple[str, ...] = (
    "verifier/proofs.py",
    "verifier/ast_check.py",
    "verifier/gate.py",
    "candidates/contracts.py",
    "bench/oracle.py",
)

LOCKED_RELPATHS: tuple[str, ...] = SPEC_LOCKED_RELPATHS + PACKAGE_LOCKED_RELPATHS


class SpecIntegrityError(Exception):
    """Raised when a locked artifact does not match the SpecLock manifest."""

    def __init__(self, message: str, *, mismatches: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.mismatches = mismatches
        self.exit_code = 2


@dataclass(frozen=True)
class SpecLock:
    algorithm: str
    files: Mapping[str, str]
    notes: str = (
        "Immutable spec wall. Candidate generators must never rewrite these files. "
        "verify_spec_integrity() is required before theorem, verdict, and bench."
    )

    def file_sha(self, relpath: str) -> str:
        return self.files[relpath]


def spec_root(root: str | Path | None = None) -> Path:
    return Path(root) if root is not None else Path(SPEC_ROOT)


def spec_lock_path(root: str | Path | None = None) -> Path:
    return spec_root(root) / LOCK_FILENAME


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_lock_payload(files: Mapping[str, str], algorithm: str = HASH_ALG) -> dict:
    ordered = {k: files[k] for k in sorted(files)}
    return {
        "algorithm": algorithm,
        "files": ordered,
        "notes": (
            "Immutable spec wall. Candidate generators must never rewrite these files. "
            "verify_spec_integrity() is required before theorem, verdict, and bench."
        ),
    }


def _resolve_locked_path(rel: str, spec_dir: Path) -> Path:
    if rel in PACKAGE_LOCKED_RELPATHS:
        sibling = spec_dir.parent / rel
        if sibling.is_file():
            return sibling
        return Path(PACKAGE_ROOT) / rel
    return spec_dir / rel


def compute_file_hashes(
    root: str | Path | None = None,
    relpaths: Iterable[str] = LOCKED_RELPATHS,
) -> dict[str, str]:
    base = spec_root(root)
    out: dict[str, str] = {}
    missing: list[str] = []
    for rel in relpaths:
        path = _resolve_locked_path(rel, base)
        if not path.is_file():
            missing.append(rel)
            continue
        out[rel] = sha256_file(path)
    if missing:
        raise SpecIntegrityError(
            f"locked spec artifacts missing: {missing}",
            mismatches=tuple(missing),
        )
    return out


def load_spec_lock(root: str | Path | None = None) -> SpecLock:
    path = spec_lock_path(root)
    if not path.is_file():
        raise SpecIntegrityError(f"SpecLock manifest missing: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("algorithm") != HASH_ALG:
        raise SpecIntegrityError(f"unsupported SpecLock algorithm {raw.get('algorithm')!r}")
    files = raw.get("files")
    if not isinstance(files, dict) or not files:
        raise SpecIntegrityError("SpecLock 'files' map is missing or empty")
    return SpecLock(algorithm=raw["algorithm"], files=dict(files), notes=raw.get("notes", ""))


def verify_spec_integrity(root: str | Path | None = None) -> SpecLock:
    """Assert every locked file matches the committed SHA-256 manifest.

    Called before verification AND before benchmarking. Any mismatch raises
    SpecIntegrityError (CLI maps this to a non-zero exit).
    """
    lock = load_spec_lock(root)
    actual = compute_file_hashes(root)
    mismatches: list[str] = []
    for rel, expected in lock.files.items():
        got = actual.get(rel)
        if got is None:
            mismatches.append(f"{rel}: missing on disk")
        elif got != expected:
            mismatches.append(f"{rel}: expected {expected} got {got}")
    extra = sorted(set(actual) - set(lock.files))
    missing_from_disk = sorted(set(lock.files) - set(actual))
    for rel in extra:
        mismatches.append(f"{rel}: present on disk but not in SpecLock")
    for rel in missing_from_disk:
        if not any(rel in m for m in mismatches):
            mismatches.append(f"{rel}: listed in SpecLock but missing on disk")
    if mismatches:
        raise SpecIntegrityError(
            "SpecLock integrity check FAILED (tamper or drift detected):\n  "
            + "\n  ".join(mismatches),
            mismatches=tuple(mismatches),
        )
    return lock


class SpecLockSealedError(SpecIntegrityError):
    """Raised when write-lock would overwrite an existing sealed SpecLock."""

    def __init__(self, message: str, *, mismatches: tuple[str, ...] = ()) -> None:
        super().__init__(message, mismatches=mismatches)
        self.exit_code = 2


def _lock_diff(existing: Mapping[str, str], proposed: Mapping[str, str]) -> list[str]:
    lines: list[str] = []
    for rel in sorted(set(existing) | set(proposed)):
        old = existing.get(rel)
        new = proposed.get(rel)
        if old == new:
            continue
        if old is None:
            lines.append(f"{rel}: NEW {new}")
        elif new is None:
            lines.append(f"{rel}: REMOVED (was {old})")
        else:
            lines.append(f"{rel}: {old} -> {new}")
    return lines


def write_spec_lock(root: str | Path | None = None, *, force: bool = False) -> SpecLock:
    """Rebuild the committed manifest from the current locked files.

    Used only when authoring the spec wall itself, never by candidate generators.
    Refuses to overwrite an existing `spec_lock.json` unless `force=True`
    (`--force-reseal`).
    """
    files = compute_file_hashes(root)
    path = spec_lock_path(root)
    if path.is_file() and not force:
        existing = load_spec_lock(root)
        diff = _lock_diff(existing.files, files)
        detail = "\n  ".join(diff) if diff else "(no hash changes; lock is already sealed)"
        raise SpecLockSealedError(
            f"refusing to overwrite existing SpecLock at {path}. "
            "Pass --force-reseal to reseal the immutable wall.\n  "
            + detail,
            mismatches=tuple(diff),
        )
    payload = canonical_lock_payload(files)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return SpecLock(algorithm=payload["algorithm"], files=payload["files"], notes=payload["notes"])
