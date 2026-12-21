"""On-disk dataset and canonical result encodings.

Header (128 bytes, little-endian):
    magic        u32    'RTNB' (0x424E5452)
    version      u16    1
    kind         u16    dataset kind id
    n            u64    row count (multiple of 64)
    lo           i64    W2 exclusive lower bound (a > lo)
    hi           i64    W2 exclusive upper bound (a < hi)
    thresh       i64    W3/W4/W6 threshold (a > thresh)
    seed         u64
    n_pages      u32
    page_rows    u32
    packed_off   u64    file offset of 10-bit packed payload
    zlib_off     u64    file offset of zlib tile stream
    zlib_len     u64
    pad          48 bytes

Payload (all offsets 64-byte aligned after the header):
    a[n] i64, b[n] i64, c[n] i64
    valid[ceil(n/8)] u8     Arrow LSB-first (1 = valid)
    packed_u10              5 bytes per 4 values, n % 4 == 0
    zlib_stream             n_pages * (u32 clen + zlib-wrapped page)

Each W6 page is PAGE_ROWS rows of a||b||c||valid = PAGE_ROWS*24 + PAGE_ROWS/8 bytes.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

MAGIC = 0x424E5452  # 'RTNB' little-endian
VERSION = 1
HEADER_SIZE = 128
HEADER_STRUCT = struct.Struct("<IHHQqqqQIIQQQ")  # 80 bytes
assert HEADER_STRUCT.size == 80

DATASET_KINDS = (
    "sorted",
    "random_walk",
    "low_entropy",
    "splitmix64",
    "zipfian",
    "bursty_nulls",
)
KIND_TO_ID = {name: i for i, name in enumerate(DATASET_KINDS)}
ID_TO_KIND = {i: name for name, i in KIND_TO_ID.items()}

WORKLOADS = (
    "W1_numerical",
    "W2_filter",
    "W3_cond_arith",
    "W4_reduction",
    "W5_bitmanip",
    "W6_compressed",
)


def align64(n: int) -> int:
    return (n + 63) & ~63


def valid_nbytes(n: int) -> int:
    return (n + 7) // 8


def packed_nbytes(n: int) -> int:
    if n % 4 != 0:
        raise ValueError(f"n={n} is not a multiple of 4 (u10 packing)")
    return (n // 4) * 5


def page_bytes(page_rows: int) -> int:
    return page_rows * 24 + page_rows // 8


class DatasetHeader(NamedTuple):
    magic: int
    version: int
    kind: int
    n: int
    lo: int
    hi: int
    thresh: int
    seed: int
    n_pages: int
    page_rows: int
    packed_off: int
    zlib_off: int
    zlib_len: int

    @property
    def kind_name(self) -> str:
        return ID_TO_KIND.get(self.kind, f"kind{self.kind}")


@dataclass
class Dataset:
    header: DatasetHeader
    a: np.ndarray  # int64
    b: np.ndarray
    c: np.ndarray
    valid: np.ndarray  # uint8 bitmap
    packed: np.ndarray  # uint8
    zlib: bytes

    @property
    def n(self) -> int:
        return int(self.header.n)

    @property
    def kind_name(self) -> str:
        return self.header.kind_name

    def validity_bool(self) -> np.ndarray:
        """Expand LSB-first validity bitmap to shape (n,) bool."""
        n = self.n
        bits = np.unpackbits(self.valid, bitorder="little")[:n].astype(bool)
        return bits

    def input_bytes(self) -> int:
        """Logical input bytes touched by a typical kernel (a+b+c+valid)."""
        n = self.n
        return n * 24 + valid_nbytes(n)


def pack_header(h: DatasetHeader) -> bytes:
    raw = HEADER_STRUCT.pack(
        h.magic,
        h.version,
        h.kind,
        h.n,
        h.lo,
        h.hi,
        h.thresh,
        h.seed,
        h.n_pages,
        h.page_rows,
        h.packed_off,
        h.zlib_off,
        h.zlib_len,
    )
    return raw + b"\x00" * (HEADER_SIZE - len(raw))


def unpack_header(blob: bytes) -> DatasetHeader:
    if len(blob) < HEADER_SIZE:
        raise ValueError("truncated dataset header")
    fields = HEADER_STRUCT.unpack(blob[: HEADER_STRUCT.size])
    h = DatasetHeader(*fields)
    if h.magic != MAGIC:
        raise ValueError(f"bad magic {h.magic:#x}")
    if h.version != VERSION:
        raise ValueError(f"unsupported version {h.version}")
    return h


def save_dataset(path: Path, ds: Dataset) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_serialize_dataset(ds))


def _serialize_dataset(ds: Dataset) -> bytes:
    n = ds.n
    off_a = HEADER_SIZE
    off_b = off_a + n * 8
    off_c = off_b + n * 8
    off_valid = off_c + n * 8
    off_packed = align64(off_valid + valid_nbytes(n))
    off_zlib = align64(off_packed + packed_nbytes(n))
    h = ds.header._replace(
        packed_off=off_packed,
        zlib_off=off_zlib,
        zlib_len=len(ds.zlib),
    )
    buf = bytearray(off_zlib + len(ds.zlib))
    buf[:HEADER_SIZE] = pack_header(h)
    buf[off_a:off_b] = ds.a.astype("<i8", copy=False).tobytes()
    buf[off_b:off_c] = ds.b.astype("<i8", copy=False).tobytes()
    buf[off_c:off_valid] = ds.c.astype("<i8", copy=False).tobytes()
    vb = bytes(ds.valid)
    buf[off_valid : off_valid + len(vb)] = vb
    buf[off_packed : off_packed + len(ds.packed)] = bytes(ds.packed)
    buf[off_zlib:] = ds.zlib
    return bytes(buf)


def load_dataset(path: Path) -> Dataset:
    blob = path.read_bytes()
    h = unpack_header(blob)
    n = h.n
    off_a = HEADER_SIZE
    off_b = off_a + n * 8
    off_c = off_b + n * 8
    off_valid = off_c + n * 8
    vlen = valid_nbytes(n)
    a = np.frombuffer(blob, dtype="<i8", count=n, offset=off_a).copy()
    b = np.frombuffer(blob, dtype="<i8", count=n, offset=off_b).copy()
    c = np.frombuffer(blob, dtype="<i8", count=n, offset=off_c).copy()
    valid = np.frombuffer(blob, dtype=np.uint8, count=vlen, offset=off_valid).copy()
    packed = np.frombuffer(
        blob, dtype=np.uint8, count=packed_nbytes(n), offset=h.packed_off
    ).copy()
    zlib = blob[h.zlib_off : h.zlib_off + h.zlib_len]
    return Dataset(header=h, a=a, b=b, c=c, valid=valid, packed=packed, zlib=zlib)


def encode_result(workload: str, count: int, payload: bytes, extra_u64: int = 0) -> bytes:
    """Canonical result blob: u64 count | u64 extra | payload.

    extra is W5 popcount, 0 otherwise. count is the number of payload
    elements (i64 for W1-W4/W6, u32 for W5).
    """
    return struct.pack("<QQ", count, extra_u64) + payload


def decode_result(blob: bytes) -> tuple[int, int, bytes]:
    if len(blob) < 16:
        raise ValueError("truncated result")
    count, extra = struct.unpack_from("<QQ", blob, 0)
    return count, extra, blob[16:]


def result_digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()
