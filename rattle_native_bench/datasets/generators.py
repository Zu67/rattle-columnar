"""Deterministic dataset generators.

Structured families (predictable branches / low entropy):
    sorted, random_walk, low_entropy

Unpredictable / non-periodic families:
    splitmix64 (high-entropy), zipfian (skew), bursty_nulls (clustered validity)
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from .format import (
    MAGIC,
    VERSION,
    Dataset,
    DatasetHeader,
    KIND_TO_ID,
    packed_nbytes,
    page_bytes,
    save_dataset,
    valid_nbytes,
)


def splitmix64(state: int) -> tuple[int, int]:
    """SplitMix64: returns (new_state, u64 output)."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


def splitmix64_array(n: int, seed: int) -> np.ndarray:
    """Vectorized SplitMix64 stream as uint64[n]."""
    # Sequential recurrence; Numba is not a dependency, so we stream in Python
    # for small n and a compact C-backed loop for large n via numpy fromiter
    # would be slow. Use a NumPy implementation of the recurrence in chunks
    # of the golden-ratio increment: the increment is constant so
    # state_i = seed + (i+1)*GOLDEN (mod 2^64), then the mix is elementwise.
    golden = np.uint64(0x9E3779B97F4A7C15)
    idx = np.arange(1, n + 1, dtype=np.uint64)
    z = np.uint64(seed) + idx * golden
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z


def _signed_uniform(u: np.ndarray, lo: int, span: int) -> np.ndarray:
    """Map uint64 -> signed int64 in [lo, lo+span)."""
    return (lo + (u % np.uint64(span)).astype(np.int64)).astype(np.int64)


def _pack_validity(bits: np.ndarray) -> np.ndarray:
    n = bits.size
    nbytes = valid_nbytes(n)
    out = np.zeros(nbytes, dtype=np.uint8)
    # pad to multiple of 8
    padded = np.zeros(nbytes * 8, dtype=np.uint8)
    padded[:n] = bits.astype(np.uint8)
    packed = np.packbits(padded, bitorder="little")
    out[:] = packed[:nbytes]
    return out


def pack_u10(vals: np.ndarray) -> np.ndarray:
    """Pack uint32 values (masked to 10 bits) into 5-byte groups of 4.

    Matches `col_pack_u10` / `c_pack_u10` in this repository (LSB-first).
    """
    n = int(vals.size)
    if n % 4 != 0:
        raise ValueError("pack_u10 requires n % 4 == 0")
    v = vals.astype(np.uint32, copy=False) & np.uint32(0x3FF)
    groups = n // 4
    out = np.zeros(groups * 5, dtype=np.uint8)
    v0 = v[0::4]
    v1 = v[1::4]
    v2 = v[2::4]
    v3 = v[3::4]
    out[0::5] = (v0 & 0xFF).astype(np.uint8)
    out[1::5] = (((v0 >> 8) & 0x03) | ((v1 & 0x3F) << 2)).astype(np.uint8)
    out[2::5] = (((v1 >> 6) & 0x0F) | ((v2 & 0x0F) << 4)).astype(np.uint8)
    out[3::5] = (((v2 >> 4) & 0x3F) | ((v3 & 0x03) << 6)).astype(np.uint8)
    out[4::5] = ((v3 >> 2) & 0xFF).astype(np.uint8)
    return out


def unpack_u10(packed: np.ndarray, n: int) -> np.ndarray:
    if n % 4 != 0:
        raise ValueError("unpack_u10 requires n % 4 == 0")
    groups = n // 4
    b0 = packed[0::5][:groups].astype(np.uint32)
    b1 = packed[1::5][:groups].astype(np.uint32)
    b2 = packed[2::5][:groups].astype(np.uint32)
    b3 = packed[3::5][:groups].astype(np.uint32)
    b4 = packed[4::5][:groups].astype(np.uint32)
    out = np.empty(n, dtype=np.uint32)
    out[0::4] = b0 | ((b1 & 0x03) << 8)
    out[1::4] = (b1 >> 2) | ((b2 & 0x0F) << 6)
    out[2::4] = (b2 >> 4) | ((b3 & 0x3F) << 4)
    out[3::4] = (b3 >> 6) | (b4 << 2)
    return out


def _zipf_ranks(n: int, seed: int, n_keys: int = 256, s: float = 1.2) -> np.ndarray:
    """Zipf-skewed keys in 0..n_keys-1 via inverse-CDF on a discrete Zipf."""
    ranks = np.arange(1, n_keys + 1, dtype=np.float64)
    weights = ranks ** (-s)
    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    u = (splitmix64_array(n, seed) >> 11).astype(np.float64) / float(1 << 53)
    return np.searchsorted(cdf, u).astype(np.int64)


def _bursty_valid_bits(n: int, seed: int, p_valid: float = 0.80) -> np.ndarray:
    """Clustered validity: geometric runs of 1s and 0s, mean run ~64."""
    rng_u = splitmix64_array(n + 8, seed ^ 0xC0FFEE)
    bits = np.empty(n, dtype=np.uint8)
    i = 0
    k = 0
    valid = 1
    while i < n:
        # run length in [8, 256], slightly biased by p_valid
        u = int(rng_u[k % rng_u.size])
        k += 1
        run = 8 + (u % 249)
        if valid:
            # stretch valid runs when p_valid is high
            if (u >> 8) % 1000 < int(p_valid * 1000):
                run = min(256, run * 2)
        else:
            if (u >> 8) % 1000 < int((1.0 - p_valid) * 1000):
                run = max(8, run // 2)
        j = min(n, i + run)
        bits[i:j] = valid
        i = j
        valid = 1 - valid
    return bits


def _build_zlib_stream(a, b, c, valid, n: int, page_rows: int) -> tuple[bytes, int]:
    """RFC 1950 zlib-wrapped tiles: [u32 clen][bytes] per page."""
    if page_rows == 0 or n % page_rows != 0:
        raise ValueError(f"n={n} must be a multiple of page_rows={page_rows}")
    n_pages = n // page_rows
    v_page = page_rows // 8
    chunks = []
    for p in range(n_pages):
        sl = slice(p * page_rows, (p + 1) * page_rows)
        page = (
            a[sl].astype("<i8").tobytes()
            + b[sl].astype("<i8").tobytes()
            + c[sl].astype("<i8").tobytes()
            + valid[p * v_page : (p + 1) * v_page].tobytes()
        )
        assert len(page) == page_bytes(page_rows)
        comp = zlib.compress(page, 6)
        chunks.append(np.uint32(len(comp)).tobytes() + comp)
    return b"".join(chunks), n_pages


def generate_dataset(
    kind: str,
    n: int,
    seed: int = 0x9E3779B97F4A7C15,
    page_rows: int = 256,
) -> Dataset:
    if kind not in KIND_TO_ID:
        raise ValueError(f"unknown dataset kind {kind!r}")
    if n < 64 or n % 64 != 0:
        raise ValueError(f"n={n} must be a multiple of 64 and >= 64")
    if page_rows < 8 or page_rows % 8 != 0 or n % page_rows != 0:
        raise ValueError(f"page_rows={page_rows} must divide n={n} and be a multiple of 8")

    u_a = splitmix64_array(n, seed)
    u_b = splitmix64_array(n, seed ^ 0xD1B54A32D192ED03)
    u_c = splitmix64_array(n, seed ^ 0xA0761D6478BD642F)

    b = _signed_uniform(u_b, -500_000, 1_000_000)
    c = _signed_uniform(u_c, -500_000, 1_000_000)

    if kind == "sorted":
        a = (np.arange(n, dtype=np.int64) - (n // 2)).astype(np.int64)
        bits = np.ones(n, dtype=np.uint8)
        lo, hi, thresh = -n // 8, n // 8, 0
    elif kind == "random_walk":
        steps = (u_a % np.uint64(7)).astype(np.int64) - 3
        a = np.cumsum(steps, dtype=np.int64)
        bits = np.ones(n, dtype=np.uint8)
        lo, hi, thresh = -20, 20, 0
    elif kind == "low_entropy":
        # Eight distinct keys, 64-row runs (highly predictable).
        keys = np.array([-400, -100, 50, 120, 200, 350, 800, 1200], dtype=np.int64)
        a = np.repeat(np.tile(keys, (n // 64 + 8) // 8), 64)[:n].astype(np.int64)
        bits = np.ones(n, dtype=np.uint8)
        bits[7::16] = 0  # periodic 1/16 nulls
        lo, hi, thresh = 100, 400, 100
    elif kind == "splitmix64":
        a = _signed_uniform(u_a, -500_000, 1_000_000)
        bits = ((u_a >> 40) % np.uint64(10) < np.uint64(8)).astype(np.uint8)  # ~80% valid
        lo, hi, thresh = -50_000, 50_000, 0
    elif kind == "zipfian":
        ranks = _zipf_ranks(n, seed, n_keys=256, s=1.25)
        # Map ranks onto a signed domain so a handful of hot keys dominate.
        a = (ranks * 97 - 4000).astype(np.int64)
        bits = ((u_b >> 33) % np.uint64(10) < np.uint64(9)).astype(np.uint8)
        lo, hi, thresh = -2000, 2000, 0
    elif kind == "bursty_nulls":
        a = _signed_uniform(u_a, -500_000, 1_000_000)
        bits = _bursty_valid_bits(n, seed ^ 0xDEADBEEF, p_valid=0.80)
        lo, hi, thresh = -50_000, 50_000, 0
    else:  # pragma: no cover
        raise ValueError(kind)

    valid = _pack_validity(bits)
    packed = pack_u10((u_a & np.uint64(0x3FF)).astype(np.uint32))
    zlib_bytes, n_pages = _build_zlib_stream(a, b, c, valid, n, page_rows)

    header = DatasetHeader(
        magic=MAGIC,
        version=VERSION,
        kind=KIND_TO_ID[kind],
        n=n,
        lo=int(lo),
        hi=int(hi),
        thresh=int(thresh),
        seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
        n_pages=n_pages,
        page_rows=page_rows,
        packed_off=0,
        zlib_off=0,
        zlib_len=len(zlib_bytes),
    )
    return Dataset(
        header=header, a=a, b=b, c=c, valid=valid, packed=packed, zlib=zlib_bytes
    )


def write_generated(
    out_dir: Path,
    n: int,
    seed: int = 0x9E3779B97F4A7C15,
    page_rows: int = 256,
    kinds: tuple[str, ...] | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind in kinds or tuple(KIND_TO_ID):
        ds = generate_dataset(kind, n=n, seed=seed, page_rows=page_rows)
        path = out_dir / f"{kind}_n{n}.rtnb"
        save_dataset(path, ds)
        paths.append(path)
    return paths
