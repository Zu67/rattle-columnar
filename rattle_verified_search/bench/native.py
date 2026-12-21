"""Fair native GCC/Clang `-O3 -march=native` baseline (F-101).

Compiles a straightforward one-pass C kernel with the host C compiler and
records compiler identity (binary, version, flags) so Track 4 reports compare
verified Rattle/C-twin candidates against an optimized native compiler baseline.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rattle_verified_search.candidates.generator import candidate_by_id
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.verifier.assemble import locked_paths
from rattle_verified_search.verifier.dry_run import DryRunError, _compile_c

NATIVE_BASELINE_ID = "native_c_o3_march_native"
NATIVE_FLAGS = ("-O3", "-march=native", "-std=c11")


@dataclass(frozen=True)
class NativeCompiler:
    binary: str
    version: str
    flags: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "compiler": Path(self.binary).name,
            "path": self.binary,
            "version": self.version.strip(),
            "flags": list(self.flags),
        }


def detect_native_cc() -> NativeCompiler:
    """Prefer `$CC`, then gcc, then clang. Hard-error if none are available."""
    candidates: list[str] = []
    env = os.environ.get("CC")
    if env:
        candidates.append(env)
    candidates.extend(["gcc", "clang"])
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        path = shutil.which(cand)
        if path is None:
            continue
        ver = subprocess.run(
            [path, "--version"], capture_output=True, text=True, check=False
        )
        version = (ver.stdout or ver.stderr or path).splitlines()[0] if (ver.stdout or ver.stderr) else path
        return NativeCompiler(binary=path, version=version, flags=NATIVE_FLAGS)
    raise DryRunError("no GCC or Clang found for native -O3 -march=native baseline")


def compile_native_baseline(
    spec_id: str,
    dest: Path,
    *,
    spec_root: Path | None = None,
    cc: NativeCompiler | None = None,
) -> NativeCompiler:
    """Compile fused one-pass C with the detected native compiler."""
    compiler = cc or detect_native_cc()
    # Straightforward one-pass loop (fused_streaming), not the two-stage scalar.
    cid = "fused_streaming"
    if spec_id not in (FILTERED_AFFINE_ID, MASKED_REDUCTION_ID):
        raise KeyError(spec_id)
    kernel = candidate_by_id(spec_id, cid).c_kernel
    harness = locked_paths(spec_id, spec_root)["c_harness"]
    _compile_c(
        kernel,
        harness,
        dest,
        cc=compiler.binary,
        extra_cflags=compiler.flags,
    )
    return compiler
