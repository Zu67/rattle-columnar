"""Compile C/C++/Rust baselines; skip missing toolchains."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], cwd: Path, env: dict | None = None) -> tuple[bool, str]:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        return False, (p.stderr or p.stdout)[-2000:]
    return True, "ok"


def build_all(out: dict) -> dict:
    """Populate out['builds'] with {name: path or SKIPPED}."""
    builds: dict[str, dict] = {}
    c_dir = BENCH / "baselines/c"
    cpp_dir = BENCH / "baselines/cpp"
    rust_dir = BENCH / "baselines/rust"

    if shutil.which("gcc") and shutil.which("make"):
        ok, msg = _run(["make", "-j", str(os.cpu_count() or 2), "all"], c_dir)
        builds["c_make"] = {"ok": ok, "log": msg if not ok else "ok"}
        if ok:
            for name in ("c_gcc_autovec", "c_gcc_avx2", "c_gcc_avx512"):
                p = c_dir / "build" / name
                builds[name] = {"ok": p.is_file(), "path": str(p) if p.is_file() else None}
        if shutil.which("clang"):
            for name in ("c_clang_autovec", "c_clang_avx2", "c_clang_avx512"):
                p = c_dir / "build" / name
                builds[name] = {"ok": p.is_file(), "path": str(p) if p.is_file() else None}
    else:
        builds["c_make"] = {"ok": False, "log": "gcc/make missing"}

    if shutil.which("g++"):
        ok, msg = _run(["make", "-j", str(os.cpu_count() or 2), "all"], cpp_dir)
        builds["cpp_make"] = {"ok": ok, "log": msg if not ok else "ok"}
        for name in ("cpp_gcc", "cpp_clang"):
            p = cpp_dir / "build" / name
            builds[name] = {"ok": p.is_file(), "path": str(p) if p.is_file() else None}
    elif shutil.which("clang++") and shutil.which("clang") and shutil.which("make"):
        # g++ missing: still build cpp_clang. The Makefile discovers libstdc++
        # paths via $(CXX_GCC), so point it at clang++ (which reports the same
        # libstdc++ dirs); otherwise an empty `-L` swallows `-c` and linking fails.
        target = cpp_dir / "build" / "cpp_clang"
        ok, msg = _run(["make", str(target), "CXX_GCC=clang++"], cpp_dir)
        builds["cpp_make"] = {"ok": ok, "log": (msg if not ok else "ok") + " (g++ missing; cpp_clang only)"}
        builds["cpp_gcc"] = {"ok": False, "path": None, "log": "g++ missing"}
        builds["cpp_clang"] = {"ok": ok and target.is_file(), "path": str(target) if target.is_file() else None}
    else:
        builds["cpp_make"] = {"ok": False, "log": "g++ missing"}

    if shutil.which("cargo"):
        env = os.environ.copy()
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS") or "") + " -C target-cpu=native"
        # Prefer explicit AVX-512 kernels (needs rustc nightly stdarch). Fall back
        # to stable: AVX2 intrinsics + native autovec of scalar loops.
        env_nightly = env.copy()
        env_nightly["RUSTC_BOOTSTRAP"] = "1"
        ok, msg = _run(
            ["cargo", "build", "--release", "--features", "nightly-avx512"],
            rust_dir,
            env=env_nightly,
        )
        rust_log = "ok (nightly-avx512)"
        if not ok:
            ok, msg = _run(["cargo", "build", "--release"], rust_dir, env=env)
            rust_log = "ok (stable, AVX-512 stdarch unavailable)"
        if not ok:
            builds["rust"] = {"ok": False, "log": msg}
        else:
            exe = rust_dir / "target/release/rattle_native_bench"
            builds["rust"] = {
                "ok": exe.is_file(),
                "path": str(exe) if exe.is_file() else None,
                "log": rust_log,
            }
    else:
        builds["rust"] = {"ok": False, "log": "cargo missing"}

    out["builds"] = builds
    return builds
