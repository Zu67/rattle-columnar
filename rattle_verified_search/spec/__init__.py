"""Immutable functional specifications and the cryptographic SpecLock wall."""

from rattle_verified_search.spec.lock import (
    SpecIntegrityError,
    SpecLock,
    load_spec_lock,
    spec_lock_path,
    verify_spec_integrity,
)
from rattle_verified_search.spec.metadata import SPEC_CATALOG, spec_metadata

__all__ = [
    "SPEC_CATALOG",
    "SpecIntegrityError",
    "SpecLock",
    "load_spec_lock",
    "spec_lock_path",
    "spec_metadata",
    "verify_spec_integrity",
]
