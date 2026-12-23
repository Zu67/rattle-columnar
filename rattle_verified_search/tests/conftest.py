from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rattle_verified_search.spec.lock import verify_spec_integrity
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID


@pytest.fixture(scope="session", autouse=True)
def _ensure_lock() -> None:
    verify_spec_integrity()


@pytest.fixture()
def work_dir(tmp_path: Path) -> Path:
    d = tmp_path / "work"
    d.mkdir()
    return d


@pytest.fixture()
def affine_id() -> str:
    return FILTERED_AFFINE_ID


@pytest.fixture()
def reduce_id() -> str:
    return MASKED_REDUCTION_ID
