"""ctypes loader for the compiled C kernel shared library.

Each ISA lives in its own translation unit compiled with strict flags so
GCC/Clang cannot emit EVEX inside hw_avx2 or VL/BW/DQ ops inside hw_avx512f.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

from rattle_hw_dispatch.reference import KernelOutput, wrap64

HERE = Path(__file__).resolve().parent
C_DIR = HERE / "candidates"
BUILD_DIR = C_DIR / "build"

# File-level ISA flags. Never pass -mavx512* while compiling AVX2 or scalar.
NO_AVX512 = (
    "-mno-avx512f",
    "-mno-avx512vl",
    "-mno-avx512bw",
    "-mno-avx512dq",
    "-mno-avx512vbmi2",
)

TU_CFLAGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("kernels_scalar.c", ()),
    ("kernels_avx2.c", ("-mavx2",) + NO_AVX512),
    (
        "kernels_avx512f.c",
        ("-mavx2", "-mavx512f", "-mno-avx512vl", "-mno-avx512bw", "-mno-avx512dq", "-mno-avx512vbmi2"),
    ),
    (
        "kernels_avx512_vl_bw_dq.c",
        ("-mavx2", "-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq", "-mno-avx512vbmi2"),
    ),
    (
        "kernels_avx512_vbmi2.c",
        ("-mavx2", "-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq", "-mavx512vbmi2"),
    ),
    ("kernels_dispatch.c", ()),
)

COMMON_CFLAGS = ("-O3", "-fPIC", "-fno-lto", "-std=c11")


class _KernelResult(ctypes.Structure):
    _fields_ = [("written", ctypes.c_uint64), ("reduce_sum", ctypes.c_int64)]


def _compile_tu(cc: str, src: Path, dest: Path, extra: tuple[str, ...]) -> None:
    cmd = [cc, *COMMON_CFLAGS, *extra, "-c", "-o", str(dest), str(src)]
    subprocess.check_call(cmd)


def compile_kernels(cc: str = "gcc", extra_cflags: list[str] | None = None) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    stamp = Path(cc).name
    objs: list[Path] = []
    extra = tuple(extra_cflags or ())
    for src_name, isa_flags in TU_CFLAGS:
        src = C_DIR / src_name
        obj = BUILD_DIR / f"{src.stem}_{stamp}.o"
        _compile_tu(cc, src, obj, isa_flags + extra)
        objs.append(obj)
    probe_obj = BUILD_DIR / f"cpuid_probe_{stamp}.o"
    _compile_tu(cc, HERE / "cpuid_probe.c", probe_obj, extra)
    objs.append(probe_obj)
    dest = C_DIR / f"libkernels_{stamp}.so"
    link = [cc, "-O3", "-fPIC", "-shared", "-fno-lto", "-o", str(dest), *[str(o) for o in objs]]
    subprocess.check_call(link)
    return dest


def compile_bench(cc: str, dest: Path) -> Path:
    """Link the ISA-split kernel objects with bench_kernels.c."""
    so_stamp_unused = compile_kernels(cc)  # ensures objects exist
    del so_stamp_unused
    stamp = Path(cc).name
    bench_obj = BUILD_DIR / f"bench_kernels_{stamp}.o"
    _compile_tu(cc, C_DIR / "bench_kernels.c", bench_obj, ())
    objs = [BUILD_DIR / f"{Path(src).stem}_{stamp}.o" for src, _ in TU_CFLAGS]
    objs.append(BUILD_DIR / f"cpuid_probe_{stamp}.o")
    objs.append(bench_obj)
    cmd = [cc, "-O3", "-fno-lto", "-o", str(dest), *[str(o) for o in objs]]
    subprocess.check_call(cmd)
    return dest


def load_kernels(so_path: Path | str) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.hw_kernel_lookup.restype = ctypes.c_void_p
    lib.hw_kernel_lookup.argtypes = [ctypes.c_char_p]
    lib.hw_kernel_supported.restype = ctypes.c_int
    lib.hw_kernel_supported.argtypes = [ctypes.c_char_p]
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
