"""Partition coverage: no gaps, overlaps, duplicates, or missing rows — including n=1T math."""
from common import assert_partitions_cover, split_range, xor_interval, xor_range


def test_split_small_remainders():
    for n in (0, 1, 7, 8, 15, 16, 100, 10_000_003):
        for t in (1, 2, 3, 4, 8, 16):
            parts = split_range(n, t)
            assert_partitions_cover(parts, n)
            assert sum(e - s for s, e in parts) == n
            assert len(parts) == t


def test_trillion_partition_math():
    n = 10**12
    for t in (1, 4, 8, 16, 64):
        parts = split_range(n, t)
        assert_partitions_cover(parts, n)
        assert parts[0][0] == 0
        assert parts[-1][1] == n
        # XOR of partition intervals equals XOR of [0, n)
        x = 0
        for s, e in parts:
            x ^= xor_interval(s, e)
        assert x == xor_range(n)


def test_xor_range_matches_loop():
    acc = 0
    for i in range(10007):
        acc ^= i
        assert xor_range(i + 1) == acc
