from __future__ import annotations

import subprocess
import sys
from pathlib import Path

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
