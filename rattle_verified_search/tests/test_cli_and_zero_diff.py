from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from rattle_verified_search import default_thread_count

REPO = Path(__file__).resolve().parents[2]


def test_cli_verify_lock_ok() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rattle_verified_search", "verify-lock"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"ok": true' in proc.stdout.lower() or '"ok": true' in proc.stdout


def test_cli_write_lock_refuses_without_force_reseal() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rattle_verified_search", "write-lock"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    err = proc.stderr + proc.stdout
    assert "force-reseal" in err
    assert "refusing to overwrite" in err.lower() or "SpecLock" in err


def test_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rattle_verified_search", "search", "--help"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "--verifier-mode" in proc.stdout
    assert "dry-run-ci" in proc.stdout
    assert "rattle" in proc.stdout
    assert "--threads" in proc.stdout
    blob = proc.stdout + proc.stderr
    assert "cannot reject Rattle body-semantics" in blob or "c_twin_only" in blob


def test_default_thread_count_is_capped() -> None:
    n = default_thread_count()
    assert 1 <= n <= 4
    assert n == min(4, os.cpu_count() or 1)


def test_zero_diff_against_existing_crates() -> None:
    proc = subprocess.run(
        [
            "git",
            "diff",
            "origin/main",
            "--",
            "rattle_simd_lib/",
            "rattle_simd_compress/",
            "rattle_simd_perf/",
            "rattle_fused_sota/",
            "README.md",
            "phase1/",
            "phase2/",
            "phase3/",
            "LICENSE",
            ".gitignore",
        ],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == ""
