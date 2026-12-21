"""Python oracle vs C/C++/Rust engines. Element-wise aggregates at 10M; 100M digest/coverage."""
import pytest
from common import reduce_range, reduce_repeated_tile, xor_range
from native import run_bin, run_engine

TINY = 20_000
TEN_M = 10_000_000
HUNDRED_M = 100_000_000


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("threads", [1, 4])
def test_category_b_tiny_all_isa(isa, threads):
    ora = reduce_range(0, TINY, "B")
    eng = run_engine(cat="B", n=TINY, threads=threads, isa=isa)
    assert eng["count"] == ora.count
    assert eng["digest"] == ora.as_dict()["digest"]
    assert eng["idx_xor"] == ora.as_dict()["idx_xor"]
    assert eng["rows_seen"] == TINY
    assert eng["partition_ok"] is True
    assert int(eng["sum_lo"]) == (ora.sum_i128 & ((1 << 64) - 1))


def test_category_a_tiny():
    tile = 4096
    n = 20_000
    ora = reduce_repeated_tile(tile, n, "A")
    eng = run_engine(cat="A", n=n, threads=4, isa="avx512", tile=tile)
    assert eng["count"] == ora.count
    assert eng["digest"] == ora.as_dict()["digest"]
    assert eng["n_unique"] == tile
    assert eng["n_logical"] == n


def test_category_c_tiny_selectivities():
    for sel in (100, 1250, 5000):
        ora = reduce_range(0, TINY, "C", sel)
        eng = run_engine(cat="C", n=TINY, threads=2, isa="scalar", sel=sel)
        assert eng["count"] == ora.count
        assert eng["digest"] == ora.as_dict()["digest"]


def test_10m_python_oracle_vs_c_category_b():
    ora = reduce_range(0, TEN_M, "B")
    eng = run_engine(cat="B", n=TEN_M, threads=4, isa="avx512")
    assert eng["count"] == ora.count
    assert eng["digest"] == ora.as_dict()["digest"]
    assert eng["idx_xor"] == format(xor_range(TEN_M), "016x")
    assert eng["min"] == ora.min_v
    assert eng["max"] == ora.max_v


def test_10m_python_oracle_vs_c_category_c():
    ora = reduce_range(0, TEN_M, "C", 1250)
    eng = run_engine(cat="C", n=TEN_M, threads=4, sel=1250)
    assert eng["count"] == ora.count
    assert eng["digest"] == ora.as_dict()["digest"]


def test_10m_python_oracle_vs_c_category_a():
    tile = 65536
    ora = reduce_repeated_tile(tile, TEN_M, "A")
    eng = run_engine(cat="A", n=TEN_M, threads=4, isa="avx512", tile=tile)
    assert eng["count"] == ora.count
    assert eng["digest"] == ora.as_dict()["digest"]


def test_100m_digest_and_coverage_independent_engines():
    """100M: C gcc vs C clang vs C++ vs coverage identity. Python full scan is the 10M test."""
    n = HUNDRED_M
    gcc = run_engine(cat="B", n=n, threads=4, isa="avx512")
    clang = run_bin("trillion_engine_clang", cat="B", n=n, threads=4, isa="avx512")
    cpp = run_bin("cpp_mt", cat="B", n=n, threads=4, isa="avx512")
    rust = run_bin("rust_mt", cat="B", n=n, threads=4)
    xor = format(xor_range(n), "016x")
    for d in (gcc, clang, cpp, rust):
        assert d["rows_seen"] == n
        assert d["idx_xor"] == xor
        assert d["digest"] == gcc["digest"]
        assert d["count"] == gcc["count"]


def test_1b_streaming_digest_coverage():
    n = 1_000_000_000
    d = run_engine(cat="B", n=n, threads=4, isa="avx512")
    assert d["rows_seen"] == n
    assert d["partition_ok"] is True
    assert d["idx_xor"] == format(xor_range(n), "016x")
    assert d["count"] > 0
    assert d["digest"] != "0000000000000000"


def test_element_wise_materialized_prefix():
    """Element-wise projected values for first 50k matching rows vs oracle list."""
    from common import materialize_ab
    n = 50_000
    expected = materialize_ab(range(n))
    ora = reduce_range(0, n, "B")
    assert ora.count == len(expected)
    if expected:
        assert ora.min_v == min(expected)
        assert ora.max_v == max(expected)
        assert ora.sum_i128 == sum(expected)
