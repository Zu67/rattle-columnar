import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT.parent))

import pytest

from build import compile_all


@pytest.fixture(scope="session", autouse=True)
def _build_native():
    compile_all()
