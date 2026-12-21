"""ctypes bindings to libtrillion.so for independent-oracle tests."""
from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))


class AccC(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint64),
        ("sum", ctypes.c_ubyte * 16),  # __int128 storage is ABI-sensitive; prefer CLI JSON
        ("min_v", ctypes.c_int64),
        ("max_v", ctypes.c_int64),
        ("digest", ctypes.c_uint64),
        ("idx_xor", ctypes.c_uint64),
        ("rows_seen", ctypes.c_uint64),
    ]


def engine_bin() -> Path:
    p = BUILD / "trillion_engine_gcc"
    if not p.exists():
        from build import compile_all
        compile_all()
    return p


def run_engine(**kwargs) -> dict:
    import json
    cmd = [str(engine_bin())]
    mapping = {
        "cat": "--cat",
        "n": "--n",
        "threads": "--threads",
        "isa": "--isa",
        "tile": "--tile",
        "sel": "--sel",
        "affinity": "--affinity",
    }
    for k, flag in mapping.items():
        if k in kwargs and kwargs[k] is not None:
            cmd += [flag, str(kwargs[k])]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def run_bin(bin_name: str, **kwargs) -> dict:
    import json
    path = BUILD / bin_name
    if not path.exists():
        raise FileNotFoundError(path)
    cmd = [str(path)]
    for k, flag in {
        "cat": "--cat", "n": "--n", "threads": "--threads", "isa": "--isa",
        "tile": "--tile", "sel": "--sel", "affinity": "--affinity",
    }.items():
        if k in kwargs and kwargs[k] is not None:
            cmd += [flag, str(kwargs[k])]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)
