"""ctypes loader for the compiled C kernel shared library."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

from rattle_hw_dispatch.reference import KernelOutput, wrap64

HERE = Path(__file__).resolve().parent
C_DIR = HERE / "candidates"


class _KernelResult(ctypes.Structure):
    _fields_ = [("written", ctypes.c_uint64), ("reduce_sum", ctypes.c_int64)]


def compile_kernels(cc: str = "gcc", extra_cflags: list[str] | None = None) -> Path:
    dest = C_DIR / f"libkernels_{Path(cc).name}.so"
    flags = [
        cc,
        "-O3",
        "-fPIC",
        "-shared",
        "-mavx2",
        "-mavx512f",
        "-mavx512vl",
        "-mavx512bw",
        "-mavx512dq",
        "-o",
        str(dest),
        str(C_DIR / "kernels.c"),
    ]
    if extra_cflags:
        flags[2:2] = extra_cflags
    subprocess.check_call(flags)
    return dest


def load_kernels(so_path: Path | str) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.hw_kernel_lookup.restype = ctypes.c_void_p
    lib.hw_kernel_lookup.argtypes = [ctypes.c_char_p]
    return lib


def run_c_kernel(
    lib: ctypes.CDLL,
    symbol: str,
    a: list[int],
    b: list[int],
    c: list[int],
    bv: bytes,
    *,
    unaligned: bool = False,
) -> KernelOutput:
    n = len(a)
    extra = 1 if unaligned else 0
    A = (ctypes.c_int64 * (n + extra))()
    B = (ctypes.c_int64 * (n + extra))()
    C = (ctypes.c_int64 * (n + extra))()
    Out = (ctypes.c_int64 * (n + extra))()
    BV = (ctypes.c_uint8 * max(len(bv), (n + 7) // 8))()
    off = 1 if unaligned else 0
    for i, v in enumerate(a):
        A[i + off] = v
    for i, v in enumerate(b):
        B[i + off] = v
    for i, v in enumerate(c):
        C[i + off] = v
    for i, v in enumerate(bv):
        BV[i] = v
    fn_ptr = lib.hw_kernel_lookup(symbol.encode("ascii"))
    if not fn_ptr:
        raise LookupError(f"unknown C kernel symbol {symbol!r}")
    FUNCTYPE = ctypes.CFUNCTYPE(
        _KernelResult,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
    )
    fn = FUNCTYPE(fn_ptr)
    res = fn(
        ctypes.cast(ctypes.addressof(A) + off * 8, ctypes.POINTER(ctypes.c_int64)),
        ctypes.cast(ctypes.addressof(B) + off * 8, ctypes.POINTER(ctypes.c_int64)),
        ctypes.cast(ctypes.addressof(C) + off * 8, ctypes.POINTER(ctypes.c_int64)),
        BV,
        ctypes.cast(ctypes.addressof(Out) + off * 8, ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_size_t(n),
    )
    written = int(res.written)
    values = tuple(int(Out[off + i]) for i in range(written))
    return KernelOutput(written=written, values=values, reduce_sum=wrap64(int(res.reduce_sum)))
