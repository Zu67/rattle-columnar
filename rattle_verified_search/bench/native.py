"""Fair native GCC/Clang `-O3 -march=native` baseline (F-101).

Compiles straightforward C kernels with every available host compiler (GCC
and/or Clang) at `-O3 -march=native` and times them with the same in-process
`op=2` loop protocol as live `rattle verdict` binaries.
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
NATIVE_ID_PREFIX = "native_"
NATIVE_FLAGS = ("-O3", "-march=native", "-std=c11")

# Kernels compiled as native C baselines. fused_streaming is the primary
# apples-to-apples one-pass row; scalar and unrolled_4x_branchless_v3 are
# also built with Clang when it is available.
NATIVE_KERNELS = ("fused_streaming", "scalar_baseline", "unrolled_4x_branchless_v3")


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


def is_native_candidate_id(candidate_id: str) -> bool:
    return candidate_id == NATIVE_BASELINE_ID or candidate_id.startswith(NATIVE_ID_PREFIX)


def list_native_compilers() -> list[NativeCompiler]:
    """Return GCC and Clang independently when each is on PATH (plus `$CC`)."""
    names: list[str] = []
    env = os.environ.get("CC")
    if env:
        names.append(env)
    names.extend(["gcc", "clang"])
    seen: set[str] = set()
    out: list[NativeCompiler] = []
    for cand in names:
        path = shutil.which(cand)
        if path is None:
            continue
        resolved = str(Path(path).resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        ver = subprocess.run(
            [path, "--version"], capture_output=True, text=True, check=False
        )
        version = (ver.stdout or ver.stderr or path).splitlines()[0] if (ver.stdout or ver.stderr) else path
        out.append(NativeCompiler(binary=path, version=version, flags=NATIVE_FLAGS))
    if not out:
        raise DryRunError("no GCC or Clang found for native -O3 -march=native baseline")
    return out


def detect_native_cc() -> NativeCompiler:
    """Prefer `$CC`, then gcc, then clang. Hard-error if none are available."""
    return list_native_compilers()[0]


def native_job_id(compiler: NativeCompiler, kernel_id: str) -> str:
    name = Path(compiler.binary).name.lower()
    if "clang" in name:
        tag = "clang"
    elif "gcc" in name or name.endswith("cc"):
        tag = "gcc"
    else:
        tag = Path(compiler.binary).name
    return f"native_{tag}_o3_{kernel_id}"


def iter_native_jobs() -> list[tuple[str, str, NativeCompiler]]:
    """(job_id, candidate_id, compiler) for every available compiler × kernel."""
    compilers = list_native_compilers()
    primary = compilers[0]
    jobs: list[tuple[str, str, NativeCompiler]] = [
        (NATIVE_BASELINE_ID, "fused_streaming", primary)
    ]
    seen_ids = {NATIVE_BASELINE_ID}
    for cc in compilers:
        name = Path(cc.binary).name.lower()
        is_clang = "clang" in name
        kernels = NATIVE_KERNELS if is_clang else ("fused_streaming", "scalar_baseline")
        for kid in kernels:
            if cc.binary == primary.binary and kid == "fused_streaming":
                continue
            jid = native_job_id(cc, kid)
            if jid in seen_ids:
                continue
            seen_ids.add(jid)
            jobs.append((jid, kid, cc))
    return jobs


def compile_native_baseline(
    spec_id: str,
    dest: Path,
    *,
    spec_root: Path | None = None,
    cc: NativeCompiler | None = None,
    kernel_id: str = "fused_streaming",
) -> NativeCompiler:
    """Compile a C kernel with the given (or detected) native compiler."""
    compiler = cc or detect_native_cc()
    if spec_id not in (FILTERED_AFFINE_ID, MASKED_REDUCTION_ID):
        raise KeyError(spec_id)
    kernel = candidate_by_id(spec_id, kernel_id).c_kernel
    harness = locked_paths(spec_id, spec_root)["c_harness"]
    _compile_c(
        kernel,
        harness,
        dest,
        cc=compiler.binary,
        extra_cflags=compiler.flags,
    )
    return compiler
