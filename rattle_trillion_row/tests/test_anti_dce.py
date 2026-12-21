"""Anti-DCE: digest depends on logical indices; even-repeat Category A is not the zero digest."""
from common import reduce_range, reduce_repeated_tile, row_digest
from native import run_engine


def test_digest_changes_with_index():
    a = reduce_range(0, 1000, "B")
    b = reduce_range(1000, 2000, "B")
    assert a.digest != b.digest
    # idx_xor of a 1000-length aligned block can be 0 by the 0^1^...^n identity;
    # coverage is still checked against xor_interval, not "nonzero".
    from common import xor_interval
    assert a.idx_xor == xor_interval(0, 1000)
    assert b.idx_xor == xor_interval(1000, 2000)
    c = reduce_range(0, 1001, "B")
    assert c.idx_xor != a.idx_xor


def test_category_a_even_repeats_not_zero():
    """If digest ignored logical index and only XORed values, 2 identical passes → 0."""
    acc = reduce_repeated_tile(1024, 2048, "A")
    assert acc.digest != 0
    assert acc.count > 0
    # Two full passes of the same unique tile still mix distinct logical indices.
    one = reduce_repeated_tile(1024, 1024, "A")
    two = reduce_repeated_tile(1024, 2048, "A")
    assert two.digest != one.digest
    assert two.digest != 0


def test_engine_prints_sink_and_digest():
    d = run_engine(cat="B", n=10_000, threads=1, isa="avx512")
    assert d["digest"]
    assert d["volatile_sink"]
    assert d["digest"] != "0000000000000000" or d["count"] == 0
    assert d["rows_seen"] == 10_000


def test_row_digest_null_flag_changes_hash():
    assert row_digest(1, 2, 0) != row_digest(1, 2, 1)
