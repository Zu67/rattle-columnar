"""Deliberate-bug negative controls: the suite MUST catch these."""
import pytest
from common import (
    buggy_gap_partitions,
    reduce_range,
    reduce_range_drop_nulls,
    reduce_range_signed_mul_no_wrap,
    split_range,
    assert_partitions_cover,
)


N = 50_000


def test_off_by_one_partition_gap_is_caught():
    parts = buggy_gap_partitions(N, 4)
    with pytest.raises(AssertionError):
        assert_partitions_cover(parts, N)
    good = split_range(N, 4)
    assert_partitions_cover(good, N)


def test_dropped_null_mask_is_caught():
    good = reduce_range(0, N, "B")
    bad = reduce_range_drop_nulls(0, N)
    assert bad.count != good.count or bad.digest != good.digest
    assert bad.count > good.count  # ignoring NULLs admits extra rows


def test_wrong_overflow_sign_is_caught():
    good = reduce_range(0, N, "B")
    bad = reduce_range_signed_mul_no_wrap(0, N)
    assert bad.digest != good.digest or bad.sum_i128 != good.sum_i128 or bad.min_v != good.min_v
