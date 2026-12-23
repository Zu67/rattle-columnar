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


def _git_diff_vs_main(*pathspecs: str) -> str:
    proc = subprocess.run(
        ["git", "diff", "origin/main", "--", *pathspecs],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_zero_diff_against_existing_crates() -> None:
    # Frozen functional crates and license. README/phase1/phase2/rattle_simd_perf/
    # rattle_fused_sota may carry public-release path/doc hygiene vs origin/main;
    # their kernel sources and verified workers must still stay untouched.
    assert (
        _git_diff_vs_main(
            "rattle_simd_lib/",
            "rattle_simd_compress/",
            "phase3/",
            "LICENSE",
            ".gitignore",
        )
        == ""
    )
    # Public-release cleanup rewrites docs/driver path defaults only — not
    # verified .rt / .antt sources. Explicit worker/proof/spec trees plus a
    # repo-wide glob so every verified kernel stays zero-diff vs origin/main.
    for rel in (
        "rattle_simd_perf/src/",
        "rattle_simd_perf/bench/worker/",
        "rattle_simd_perf/proofs/",
        "rattle_simd_perf/specs/",
        "rattle_fused_sota/src/",
        "rattle_fused_sota/proofs/",
        "rattle_fused_sota/specs/",
        "phase1/*.rt",
        "phase1/*.antt",
        "phase2/primitives/",
        "phase2/fused/",
        "phase2/bench/avx512_worker/",
        "phase2/bench/avx512_col_worker/",
        ":(glob)**/*.rt",
        ":(glob)**/*.antt",
    ):
        assert _git_diff_vs_main(rel) == "", rel
