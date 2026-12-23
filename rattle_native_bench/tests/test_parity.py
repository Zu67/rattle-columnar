"""Oracle self-consistency, pack/unpack, and C-vs-oracle smoke when binaries exist."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from rattle_native_bench.datasets.format import WORKLOADS, encode_result, result_digest, save_dataset
from rattle_native_bench.datasets.generators import generate_dataset, pack_u10, unpack_u10
from rattle_native_bench.workloads.oracle import run_oracle

BENCH = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("kind", ["sorted", "splitmix64", "zipfian", "bursty_nulls"])
def test_oracle_deterministic(kind):
    ds = generate_dataset(kind, n=256, page_rows=64)
    for wl in WORKLOADS:
        a = run_oracle(wl, ds)
        b = run_oracle(wl, ds)
        assert a == b
        assert len(a) >= 16


def test_pack_unpack_u10_roundtrip():
    vals = np.arange(32, dtype=np.uint32) * 17 % 1024
    packed = pack_u10(vals)
    got = unpack_u10(packed, 32)
    assert np.array_equal(got, vals)


def test_encode_result_layout():
    blob = encode_result("W1_numerical", 2, b"\x01" * 16, extra_u64=7)
    assert blob[:8] == (2).to_bytes(8, "little")
    assert blob[8:16] == (7).to_bytes(8, "little")
    assert blob[16:] == b"\x01" * 16
    assert len(result_digest(blob)) == 64


def test_filter_matches_manual():
    ds = generate_dataset("sorted", n=256, page_rows=64)
    blob = run_oracle("W2_filter", ds)
    count = int.from_bytes(blob[:8], "little")
    payload = np.frombuffer(blob[16:], dtype="<i8")
    keep = ds.validity_bool() & (ds.a > ds.header.lo) & (ds.a < ds.header.hi)
    assert count == int(keep.sum())
    assert np.array_equal(payload, ds.a[keep])


def _run_bin_vs_oracle(binp: Path, extra: list[str] | None = None):
    ds = generate_dataset("splitmix64", n=256, page_rows=64)
    extra = extra or []
    with tempfile.TemporaryDirectory() as td:
        dpath = Path(td) / "ds.rtnb"
        opath = Path(td) / "out.bin"
        save_dataset(dpath, ds)
        for wl in WORKLOADS:
            p = subprocess.run(
                [str(binp), "--workload", wl, "--dataset", str(dpath),
                 "--output", str(opath), "--warmup", "0", "--trials", "1",
                 "--inflater", "zlib", *extra],
                capture_output=True, text=True, timeout=30,
            )
            assert p.returncode == 0, p.stderr + p.stdout
            got = opath.read_bytes()
            exp = run_oracle(wl, ds)
            assert got == exp, (
                f"{binp.name} {wl} mismatch sha "
                f"{hashlib.sha256(got).hexdigest()} vs {hashlib.sha256(exp).hexdigest()}"
            )


@pytest.mark.skipif(not (BENCH / "baselines/c/build/c_gcc_autovec").is_file(), reason="C binary not built")
def test_c_gcc_autovec_matches_oracle():
    _run_bin_vs_oracle(BENCH / "baselines/c/build/c_gcc_autovec")


@pytest.mark.skipif(not (BENCH / "baselines/c/build/c_gcc_avx2").is_file(), reason="C AVX2 not built")
def test_c_gcc_avx2_matches_oracle():
    _run_bin_vs_oracle(BENCH / "baselines/c/build/c_gcc_avx2")


@pytest.mark.skipif(not (BENCH / "baselines/cpp/build/cpp_gcc").is_file(), reason="C++ binary not built")
def test_cpp_gcc_matches_oracle():
    _run_bin_vs_oracle(BENCH / "baselines/cpp/build/cpp_gcc")


@pytest.mark.skipif(
    not (BENCH / "baselines/rust/target/release/rattle_native_bench").is_file(),
    reason="Rust binary not built",
)
def test_rust_scalar_matches_oracle():
    _run_bin_vs_oracle(
        BENCH / "baselines/rust/target/release/rattle_native_bench",
        extra=["--isa", "scalar"],
    )


@pytest.mark.parametrize("engine", ["numpy", "pyarrow", "duckdb", "polars"])
def test_engine_matches_oracle(engine):
    from rattle_native_bench.baselines.engines.impls import SkipEngine, _engine_versions, run_engine

    ver = _engine_versions().get(engine, "MISSING")
    if str(ver).startswith("MISSING"):
        pytest.skip(f"{engine} not installed")
    ds = generate_dataset("splitmix64", n=256, page_rows=64)
    for wl in WORKLOADS:
        if wl == "W5_bitmanip" and engine != "numpy":
            with pytest.raises(SkipEngine) as ei:
                run_engine(engine, wl, ds)
            assert ei.value.reason == "no_native_10bit_unpack"
            continue
        got = run_engine(engine, wl, ds)
        exp = run_oracle(wl, ds)
        assert got == exp, f"{engine} {wl} mismatch"
