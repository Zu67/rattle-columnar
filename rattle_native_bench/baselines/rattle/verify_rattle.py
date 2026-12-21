#!/usr/bin/env python3
"""Verify Track-1 Rattle workers with `rattle theorem` + `rattle verdict -O3`.

Writes `work/proof_manifest.json` with `proved`, `theorem_path`, and
`binary_sha256` for each crate.

Exit codes:
  0  both crates PASS, or the toolchain is absent (both SKIPPED)
  1  trust-audit fail, OR scalar FAIL, OR simd FAIL
     (never exit 0 when SIMD fails while scalar passed)

Never uses --unproved, axiom, admit, sorry, postulate, unsafe, or trusted.

Proofs are Level-3 memory-safety & termination, not functional equivalence
to the Track-1 oracle. See proof_meta.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # git root (rattle-columnar)
sys.path.insert(0, str(REPO / "phase2"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

try:
    from rattle_native_bench.baselines.rattle.proof_meta import (  # noqa: E402
        MANIFEST_NAME,
        PROOF_LEVEL,
        PROOF_LEVEL_NOTE,
        SIMD_SCOPE,
    )
except ImportError:  # running as a loose script
    from proof_meta import (  # noqa: E402
        MANIFEST_NAME,
        PROOF_LEVEL,
        PROOF_LEVEL_NOTE,
        SIMD_SCOPE,
    )

FORBIDDEN = ("axiom", "admit", "sorry", "postulate", "unsafe", "trusted")

SCALAR_BIN = "track1_rattle_scalar"
SIMD_BIN = "track1_rattle_simd"


def rattle_available() -> tuple[bool, str]:
    env = os.environ.get("RATTLE_ROOT")
    candidates = []
    if env:
        candidates.append(Path(env) / "build" / "rattle")
    which = shutil.which("rattle")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle"))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return True, str(c)
    return False, ""


def audit_sources() -> list[str]:
    errors = []
    word_re = re.compile(r"\b(" + "|".join(FORBIDDEN) + r")\b")
    for p in sorted(HERE.rglob("*")):
        if p.suffix not in {".rt", ".antt"}:
            continue
        for lineno, line in enumerate(p.read_text().splitlines(), 1):
            stripped = line.split("--", 1)[0].split("//", 1)[0]
            m = word_re.search(stripped)
            if m:
                errors.append(f"{p}:{lineno}: forbidden {m.group(1)}")
    return errors


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_binary(out_dir: Path, crate_name: str) -> Path | None:
    candidates = [
        out_dir / crate_name,
        out_dir / f"{crate_name}.elf",
        out_dir / "a.out",
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    if out_dir.is_dir():
        for c in sorted(out_dir.iterdir()):
            if c.is_file() and os.access(c, os.X_OK) and not c.name.startswith("."):
                return c
    return None


def _crate_record(label: str, status: str, theorem_path: Path, binary: Path | None, reason: str | None = None) -> dict:
    proved = status == "PASS" and binary is not None
    return {
        "label": label,
        "status": status,
        "proved": bool(proved),
        "theorem_path": str(theorem_path),
        "binary_path": str(binary) if binary else None,
        "binary_sha256": sha256_file(binary) if binary else None,
        "proof_level": PROOF_LEVEL,
        "reason": reason,
    }


def write_manifest(work: Path, records: dict[str, dict], extra: dict) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    manifest = {
        "proof_level": PROOF_LEVEL,
        "proof_level_note": PROOF_LEVEL_NOTE,
        "not_functional_equivalence": True,
        "simd_scope": dict(SIMD_SCOPE),
        "binaries": records,
        **extra,
    }
    path = work / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def _failed(status: str) -> bool:
    return str(status).startswith("FAIL")


def _threads_from_argv(default: int = 8) -> int:
    """Honor `--threads N` / `--threads=N` (or RATTLE_VERIFY_THREADS) to limit proof parallelism."""
    argv = sys.argv[1:]
    val = os.environ.get("RATTLE_VERIFY_THREADS")
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            val = argv[i + 1]
        elif a.startswith("--threads="):
            val = a.split("=", 1)[1]
    try:
        n = int(val) if val else default
    except ValueError:
        n = default
    return max(1, n)


def main() -> int:
    threads = _threads_from_argv()
    status = {
        "rattle_available": False,
        "trust_audit": "pending",
        "scalar": "SKIPPED",
        "simd": "SKIPPED",
        "proof_level": PROOF_LEVEL,
        "proof_level_note": PROOF_LEVEL_NOTE,
        "simd_scope": dict(SIMD_SCOPE),
    }
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    scalar_th = HERE / "scalar/invariants.antt"
    simd_th = HERE / "simd/invariants.antt"
    records = {
        "scalar": _crate_record("scalar", "SKIPPED", scalar_th, None, "pending"),
        "simd": _crate_record("simd", "SKIPPED", simd_th, None, "pending"),
    }

    errs = audit_sources()
    if errs:
        status["trust_audit"] = "FAIL"
        status["errors"] = errs
        records["scalar"]["status"] = "FAIL"
        records["scalar"]["reason"] = "trust_audit"
        records["simd"]["status"] = "FAIL"
        records["simd"]["reason"] = "trust_audit"
        write_manifest(work, records, {"rattle_available": False, "trust_audit": "FAIL", "errors": errs})
        print(json.dumps(status, indent=2))
        return 1
    status["trust_audit"] = "PASS"

    ok, path = rattle_available()
    status["rattle_available"] = ok
    status["rattle_bin"] = path
    if not ok:
        reason = (
            "rattle toolchain not installed on this VM; sources are ready for "
            "`rattle theorem` + `rattle verdict -O3` on the live box "
            "(export RATTLE_ROOT). Zero --unproved. Proofs are Level-3 "
            "memory-safety & termination, not functional equivalence."
        )
        status["reason"] = reason
        records["scalar"] = _crate_record("scalar", "SKIPPED", scalar_th, None, reason)
        records["simd"] = _crate_record("simd", "SKIPPED", simd_th, None, reason)
        write_manifest(work, records, {
            "rattle_available": False,
            "trust_audit": "PASS",
            "reason": reason,
        })
        print(json.dumps(status, indent=2))
        return 0

    import rattle_driver as d

    # W6 calls the proved RFC 1950 `zip::decompress` from Rattle's zlib example
    # crates, so link those verified library deps (same set as rattle_fused_sota).
    def _dep(sub: str, name: str) -> dict:
        base = d.BAZEL_BIN / sub / name
        return {k: str(base.with_suffix("." + k)) for k in ("rti", "rtc", "rtb", "contracts", "theorem")}

    zip_deps = [
        _dep("examples/zlib/format", "format"),
        _dep("examples/zlib/lemmas", "lemmas"),
        _dep("examples/zlib/bytes", "bytes"),
        _dep("examples/zlib/common", "common"),
        _dep("examples/zlib/blocks", "blocks"),
        _dep("examples/zlib/inflate", "inflate"),
        _dep("examples/zlib/deflate", "deflate"),
        _dep("examples/zlib/variants/assembly", "codec"),
        _dep("third_party/adler2/checksum", "checksum"),
        _dep("examples/zlib/zip", "zip"),
    ]
    missing = [f for dep in zip_deps for f in dep.values() if not Path(f).is_file()]
    if missing:
        print(json.dumps({"error": "missing zip dependency artifacts", "missing": missing}, indent=2))
        return 1

    scalar_bin = None
    simd_bin = None
    try:
        d.verify_and_build_binary(
            crate_name=SCALAR_BIN,
            root_rt=str(HERE / "scalar/src/main.rt"),
            out_dir=str(work / "scalar"),
            proofs=[("Invariants.antt", str(scalar_th)), ("Lib.antt", str(HERE / "scalar/Lib.antt"))],
            deps=zip_deps,
            o3=True,
            threads=threads,
        )
        scalar_bin = _find_binary(work / "scalar", SCALAR_BIN)
        status["scalar"] = "PASS" if scalar_bin else "FAIL: binary not produced"
    except Exception as e:  # noqa: BLE001
        status["scalar"] = f"FAIL: {e}"

    # The SIMD crate is compiled with `--processor x86-64-v4...`, and `rattle verdict`
    # requires every linked crate to have been proved for that processor. Bazel builds
    # the zlib crates for the default processor, so re-prove the same (unmodified,
    # upstream) zlib sources here with the AVX-512 processor into work/zip_v4.
    def _v4_files(pkg: Path, folder: str) -> list:
        base = pkg / folder
        if not base.is_dir():
            return []
        return [(str(f.relative_to(base)), str(f)) for f in sorted(base.rglob("*.antt"))]

    _rr = d.RATTLE_ROOT if hasattr(d, "RATTLE_ROOT") else Path("/workspace/rattle-eval/prebuilt/x/rattle/rattle")
    _v4_crates = [
        ("format", "examples/zlib/format", []),
        ("lemmas", "examples/zlib/lemmas", ["format"]),
        ("bytes", "examples/zlib/bytes", ["format", "lemmas"]),
        ("common", "examples/zlib/common", ["bytes", "format", "lemmas"]),
        ("blocks", "examples/zlib/blocks", ["bytes", "common", "format", "lemmas"]),
        ("inflate", "examples/zlib/inflate", ["bytes", "common", "format", "lemmas"]),
        ("deflate", "examples/zlib/deflate", ["blocks", "bytes", "common", "lemmas"]),
        ("codec", "examples/zlib/variants/assembly", ["common", "deflate", "inflate"]),
        ("checksum", "third_party/adler2/checksum", ["format", "lemmas"]),
        ("zip", "examples/zlib/zip", ["codec", "bytes", "common", "format", "lemmas", "checksum"]),
    ]
    zip_v4: dict = {}
    zip_v4_err = None
    for _name, _sub, _deps in _v4_crates:
        _pkg = _rr / _sub
        _specs = _v4_files(_pkg, "specs")
        _lem = _pkg / "lemmas"
        if _lem.is_dir():
            _specs += [("Lemmas/" + str(f.relative_to(_lem)), str(f)) for f in sorted(_lem.rglob("*.antt"))]
        try:
            zip_v4[_name] = d.verify_library(
                crate_name=_name,
                root_rt=str(_pkg / "src/lib.rt"),
                out_dir=str(work / "zip_v4" / _name),
                deps=[zip_v4[x] for x in _deps],
                specs=_specs,
                proofs=_v4_files(_pkg, "proofs"),
                processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
                threads=threads,
            )
        except Exception as e:  # noqa: BLE001
            zip_v4_err = f"FAIL: zlib v4 dep {_name}: {e}"
            break
    simd_deps = [zip_v4[n] for n, _, _ in _v4_crates] if zip_v4_err is None else []
    try:
        # Link the repo's already-proved AVX-512 libraries (unmodified) instead of
        # re-proving local asm fns: rattle_simd_lib (add/mul/cmp) and
        # rattle_simd_compress (vpcompressq v_compress_i64).
        lib_g1 = d.verify_library(
            crate_name="rattle_simd_lib",
            root_rt=str(REPO / "rattle_simd_lib/src/lib.rt"),
            out_dir=str(work / "rattle_simd_lib"),
            specs=[("Lib.antt", str(REPO / "rattle_simd_lib/specs/Lib.antt"))],
            proofs=[("Lib.antt", str(REPO / "rattle_simd_lib/proofs/Lib.antt"))],
            processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
            threads=threads,
        )
        lib_g2 = d.verify_library(
            crate_name="rattle_simd_compress",
            root_rt=str(REPO / "rattle_simd_compress/src/lib.rt"),
            out_dir=str(work / "rattle_simd_compress"),
            specs=[("Lib.antt", str(REPO / "rattle_simd_compress/specs/Lib.antt"))],
            proofs=[("Lib.antt", str(REPO / "rattle_simd_compress/proofs/Lib.antt"))],
            processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
            threads=threads,
        )
        simd_deps = simd_deps + [lib_g1, lib_g2]
    except Exception as e:  # noqa: BLE001
        status["simd"] = f"FAIL: simd library dep: {e}"
    try:
        if zip_v4_err is not None:
            raise RuntimeError(zip_v4_err)
        if str(status["simd"]).startswith("FAIL: simd library dep"):
            raise RuntimeError(status["simd"])
        d.verify_and_build_binary(
            crate_name=SIMD_BIN,
            root_rt=str(HERE / "simd/src/main.rt"),
            out_dir=str(work / "simd"),
            proofs=[("Invariants.antt", str(simd_th)), ("Lib.antt", str(HERE / "simd/Lib.antt"))],
            deps=simd_deps,
            o3=True,
            processor="x86-64-v4+vbmi2+vnni+vpopcntdq",
            threads=threads,
        )
        simd_bin = _find_binary(work / "simd", SIMD_BIN)
        status["simd"] = "PASS" if simd_bin else "FAIL: binary not produced"
    except Exception as e:  # noqa: BLE001
        status["simd"] = f"FAIL: {e}"

    records["scalar"] = _crate_record(
        "scalar",
        "PASS" if status["scalar"] == "PASS" else status["scalar"],
        scalar_th,
        scalar_bin,
        None if status["scalar"] == "PASS" else status["scalar"],
    )
    records["simd"] = _crate_record(
        "simd",
        "PASS" if status["simd"] == "PASS" else status["simd"],
        simd_th,
        simd_bin,
        None if status["simd"] == "PASS" else status["simd"],
    )
    write_manifest(work, records, {
        "rattle_available": True,
        "trust_audit": "PASS",
        "rattle_bin": path,
    })
    print(json.dumps(status, indent=2))
    # Fail if EITHER crate failed. SKIPPED (no toolchain) already returned 0 above.
    if _failed(status["scalar"]) or _failed(status["simd"]):
        return 1
    if status["scalar"] != "PASS" or status["simd"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
