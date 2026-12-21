"""ReviewBot fairness gates: W5 skip, W6 labels, proof gating, timing_scope."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rattle_native_bench.baselines.engines.impls import SkipEngine, run_engine
from rattle_native_bench.baselines.rattle.proof_meta import PROOF_LEVEL, SIMD_SCOPE
from rattle_native_bench.baselines.rattle.verify_rattle import _failed, sha256_file
from rattle_native_bench.datasets.generators import generate_dataset
from rattle_native_bench.harness.run import _decompressors, _rattle_gate

BENCH = Path(__file__).resolve().parents[1]


def test_w5_non_numpy_engines_skip_without_aliasing():
    ds = generate_dataset("splitmix64", n=64, page_rows=32)
    for engine in ("pyarrow", "duckdb", "polars"):
        with pytest.raises(SkipEngine) as ei:
            run_engine(engine, "W5_bitmanip", ds)
        assert ei.value.reason == "no_native_10bit_unpack"


def test_w6_decompressors_never_auto():
    assert "auto" not in _decompressors("native", "W6_compressed")
    assert _decompressors("native", "W6_compressed") == ("libdeflate", "zlib-ng", "zlib")
    assert _decompressors("engine", "W6_compressed") == ("zlib",)
    assert _decompressors("rattle", "W6_compressed") == ("rattle_zip",)
    assert _decompressors("native", "W1_numerical") == ("none",)


def test_proof_level_is_level3_not_functional():
    assert "level-3" in PROOF_LEVEL
    assert "memory-safety" in PROOF_LEVEL
    assert SIMD_SCOPE["W1_numerical"] == "simd"
    assert SIMD_SCOPE["W2_filter"] == "partial_simd"
    assert SIMD_SCOPE["W3_cond_arith"] == "partial_simd"
    assert SIMD_SCOPE["W4_reduction"] == "scalar"
    assert SIMD_SCOPE["W5_bitmanip"] == "scalar"
    assert SIMD_SCOPE["W6_compressed"] == "scalar"


def test_simd_fail_is_failed():
    assert _failed("FAIL: boom")
    assert _failed("FAIL")
    assert not _failed("PASS")
    assert not _failed("SKIPPED")


def test_rattle_gate_refuses_unverified(tmp_path):
    fake = tmp_path / "track1_rattle_scalar"
    fake.write_bytes(b"not-a-real-binary")
    gate = _rattle_gate("rattle_scalar", fake, {})
    assert gate["ok"] is False
    assert "manifest" in gate["reason"]
    assert gate["proved"] is False

    sha = sha256_file(fake)
    manifest = {
        "binaries": {
            "scalar": {
                "proved": True,
                "binary_sha256": "deadbeef",
                "proof_level": PROOF_LEVEL,
            }
        }
    }
    gate = _rattle_gate("rattle_scalar", fake, manifest)
    assert gate["ok"] is False
    assert "SHA-256" in gate["reason"]

    manifest["binaries"]["scalar"]["binary_sha256"] = sha
    gate = _rattle_gate("rattle_scalar", fake, manifest)
    assert gate["ok"] is True
    assert gate["proved"] is True
    assert gate["binary_sha256"] == sha

    gate = _rattle_gate("rattle_scalar", None, manifest)
    assert gate["ok"] is False
    assert "absent" in gate["reason"]


def test_verify_rattle_writes_manifest_and_exits_0_without_toolchain():
    p = subprocess.run(
        [sys.executable, str(BENCH / "baselines/rattle/verify_rattle.py")],
        capture_output=True,
        text=True,
        # The SIMD path re-proves the upstream zlib crates for the AVX-512 processor
        # (verdict requires processor-matched deps), so allow several minutes.
        timeout=900,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    status = json.loads(p.stdout)
    assert status["scalar"] == "SKIPPED" or status["scalar"] == "PASS"
    assert status["simd"] == "SKIPPED" or status["simd"] == "PASS"
    # Either crate FAIL must not yield exit 0 (the script returns 1).
    assert not str(status["scalar"]).startswith("FAIL")
    assert not str(status["simd"]).startswith("FAIL")
    man = BENCH / "baselines/rattle/work/proof_manifest.json"
    assert man.is_file()
    body = json.loads(man.read_text())
    assert body["proof_level"] == PROOF_LEVEL
    assert body["not_functional_equivalence"] is True
    assert "scalar" in body["binaries"]
    assert "simd" in body["binaries"]
    assert "proved" in body["binaries"]["scalar"]
    assert "theorem_path" in body["binaries"]["scalar"]
    assert "binary_sha256" in body["binaries"]["scalar"]
