from __future__ import annotations

import json
from pathlib import Path

import pytest

from rattle_verified_search.spec.lock import (
    LOCKED_RELPATHS,
    SpecIntegrityError,
    compute_file_hashes,
    load_spec_lock,
    verify_spec_integrity,
)
from rattle_verified_search.spec.metadata import SPEC_CATALOG, spec_metadata
from rattle_verified_search.bench.oracle import check_acceptance_self_test


def test_lock_covers_every_declared_artifact() -> None:
    lock = load_spec_lock()
    assert set(lock.files) == set(LOCKED_RELPATHS)
    actual = compute_file_hashes()
    assert actual == dict(lock.files)
    for rel in (
        "verifier/proofs.py",
        "candidates/contracts.py",
        "bench/oracle.py",
        "filtered_affine/invariants.antt",
        "masked_reduction/invariants.antt",
        "filtered_affine/contract.txt",
        "masked_reduction/contract.txt",
    ):
        assert rel in lock.files


def test_verify_spec_integrity_ok() -> None:
    lock = verify_spec_integrity()
    assert lock.algorithm == "sha256"
    assert len(lock.files) == len(LOCKED_RELPATHS)


def test_metadata_is_read_only_and_hashed() -> None:
    lock = load_spec_lock()
    assert "metadata.py" in lock.files
    meta = spec_metadata("filtered_affine_v1")
    assert meta.constants["a_lo"] == 100
    assert meta.constants["c_hi"] == 500
    assert meta.constants["scale"] == 3
    assert set(SPEC_CATALOG) == {"filtered_affine_v1", "masked_reduction_v1"}
    with pytest.raises(KeyError):
        spec_metadata("does_not_exist")


def test_acceptance_self_tests_match_oracle() -> None:
    for spec_id in SPEC_CATALOG:
        check_acceptance_self_test(spec_id)


def test_contract_txt_mentions_level5() -> None:
    from rattle_verified_search.spec.lock import spec_root

    for rel in ("filtered_affine/contract.txt", "masked_reduction/contract.txt"):
        text = (spec_root() / rel).read_text(encoding="utf-8")
        assert "Level: 5" in text
        assert "ensures" in text
        assert "requires" in text
