#!/usr/bin/env python3
"""Compile Track 6 native artifacts into rattle_trillion_row/build/."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
ENGINE = ROOT / "engine"
BASE = ROOT / "baselines"
NATIVE = "-O3 -march=native -pthread"
CFLAGS = f"{NATIVE} -std=c11 -Wall -Wextra -Wno-unused-parameter"
CXXFLAGS = f"{NATIVE} -std=c++20 -Wall -Wextra -Wno-unused-parameter"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def compile_all() -> dict:
    BUILD.mkdir(parents=True, exist_ok=True)
    gcc = shutil.which("gcc") or "gcc"
    # Host box has no g++; fall back to clang++ for the C++20 baseline.
    gxx = shutil.which("g++") or shutil.which("clang++") or "g++"
    clang = shutil.which("clang")
    clangxx = shutil.which("clang++")
    rustc = shutil.which("rustc")
    artifacts = {}

    run(gcc.split() + CFLAGS.split() + [
        "-o", str(BUILD / "trillion_engine_gcc"),
        str(ENGINE / "trillion_engine.c"), str(ENGINE / "kernels.c"),
        f"-I{ENGINE}",
    ])
    artifacts["engine_gcc"] = str(BUILD / "trillion_engine_gcc")

    if clang:
        run([clang] + CFLAGS.split() + [
            "-o", str(BUILD / "trillion_engine_clang"),
            str(ENGINE / "trillion_engine.c"), str(ENGINE / "kernels.c"),
            f"-I{ENGINE}",
        ])
        artifacts["engine_clang"] = str(BUILD / "trillion_engine_clang")

    run(gcc.split() + CFLAGS.split() + ["-o", str(BUILD / "stream_bench"), str(ENGINE / "stream_bench.c")])
    artifacts["stream_bench"] = str(BUILD / "stream_bench")
    run(gcc.split() + CFLAGS.split() + ["-o", str(BUILD / "storage_bench"), str(ENGINE / "storage_bench.c")])
    artifacts["storage_bench"] = str(BUILD / "storage_bench")

    run(gxx.split() + CXXFLAGS.split() + [
        "-o", str(BUILD / "cpp_mt"),
        str(BASE / "cpp_mt.cpp"), str(ENGINE / "kernels.c"),
        f"-I{ENGINE}",
    ])
    artifacts["cpp_mt"] = str(BUILD / "cpp_mt")
    if clangxx:
        try:
            run([clangxx] + CXXFLAGS.split() + [
                "-o", str(BUILD / "cpp_mt_clang"),
                str(BASE / "cpp_mt.cpp"), str(ENGINE / "kernels.c"),
                f"-I{ENGINE}",
            ])
            artifacts["cpp_mt_clang"] = str(BUILD / "cpp_mt_clang")
        except subprocess.CalledProcessError as e:
            print(f"clang++ C++ baseline skipped: {e}", flush=True)
            artifacts["cpp_mt_clang"] = None

    if rustc:
        run([rustc, "-C", "opt-level=3", "-C", "target-cpu=native",
             "-o", str(BUILD / "rust_mt"), str(BASE / "rust_mt.rs")])
        artifacts["rust_mt"] = str(BUILD / "rust_mt")
    else:
        artifacts["rust_mt"] = None

    # Shared lib for Python ctypes tests
    run(gcc.split() + CFLAGS.split() + [
        "-shared", "-fPIC", "-o", str(BUILD / "libtrillion.so"),
        str(ENGINE / "kernels.c"), f"-I{ENGINE}",
    ])
    artifacts["libtrillion"] = str(BUILD / "libtrillion.so")
    artifacts["build_dir"] = str(BUILD)
    return artifacts


if __name__ == "__main__":
    a = compile_all()
    for k, v in a.items():
        print(f"{k}: {v}")
