from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rattle_verified_search.spec.lock import SpecIntegrityError, spec_root, verify_spec_integrity


def _copy_spec(tmp: Path) -> Path:
    dest = tmp / "spec"
    shutil.copytree(spec_root(), dest)
    return dest


def test_one_byte_spec_rt_aborts() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        dest = _copy_spec(Path(td))
        target = dest / "filtered_affine" / "spec.rt"
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 0x01
        target.write_bytes(bytes(data))
        with pytest.raises(SpecIntegrityError) as ei:
            verify_spec_integrity(dest)
        assert ei.value.exit_code != 0
        assert "spec.rt" in str(ei.value)


def test_one_byte_harness_aborts() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        dest = _copy_spec(Path(td))
        target = dest / "masked_reduction" / "harness.rt"
        data = bytearray(target.read_bytes())
        data[0] ^= 0x01
        target.write_bytes(bytes(data))
        with pytest.raises(SpecIntegrityError):
            verify_spec_integrity(dest)


def test_one_byte_acceptance_aborts() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        dest = _copy_spec(Path(td))
        target = dest / "filtered_affine" / "acceptance.json"
        data = bytearray(target.read_bytes())
        data[-2] ^= 0x01
        target.write_bytes(bytes(data))
        with pytest.raises(SpecIntegrityError):
            verify_spec_integrity(dest)


def test_cli_tamper_nonzero_exit(tmp_path: Path) -> None:
    dest = _copy_spec(tmp_path)
    target = dest / "filtered_affine" / "c_harness.c"
    raw = bytearray(target.read_bytes())
    raw[40] ^= 0x20
    target.write_bytes(bytes(raw))
    proc = subprocess.run(
        [sys.executable, "-m", "rattle_verified_search", "verify-lock", "--spec-root", str(dest)],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "SpecLock" in proc.stderr or "integrity" in proc.stderr.lower() or "FAILED" in proc.stderr
