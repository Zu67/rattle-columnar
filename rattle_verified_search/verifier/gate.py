"""Verification gate: rattle theorem + rattle verdict -O3, or dry-run-ci.

In `rattle` mode, proofs are NEVER faked. Missing toolchain is a hard error.
`--unproved`, `.so`, axiom, admit, and unsafe are rejected before any command.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from rattle_verified_search import (
    RATTLE_VERDICT_LABEL,
    SIMULATED_CI_LABEL,
    VERIFICATION_SCOPE_RATTLE,
    default_thread_count,
)
from rattle_verified_search.spec.lock import sha256_bytes, sha256_file, verify_spec_integrity
from rattle_verified_search.types import Candidate, StrategyFamily, VerifyResult, VerifierMode
from rattle_verified_search.verifier.assemble import (
    assemble_rattle_crate,
    locked_paths,
)
from rattle_verified_search.verifier.ast_check import check_rattle_ast
from rattle_verified_search.verifier.dry_run import dry_run_verify
from rattle_verified_search.verifier.forbidden import scan_forbidden
from rattle_verified_search.verifier.oracle_parity import check_rattle_oracle_parity
from rattle_verified_search.verifier.proofs import (
    InvariantComposeError,
    build_proofs_antt,
    compose_invariants_antt,
)

# Pinned SHA-256 of the unmodified in-tree rattle_simd_lib sources. Drift is a
# hard error: Track 4 must never silently pick up a different SIMD library.
SIMD_LIB_SOURCE_HASHES = {
    "src/lib.rt": "3cc49c072d55632911111ecb66883f852cab97f43dade65c16f2edb0c25acfbe",
    "specs/Lib.antt": "0bf5e2172e5e7426794f1c3317d93fe1f9e4c010e7d1bf2fe25970f10f7fd8f0",
    "proofs/Lib.antt": "532038a92318e28e492ae1f944b07a85742c070b53b870dddc55d52d658846b7",
}

PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"
STD_CRATES = ("core", "os", "global", "access", "alloc", "heap", "std")


class VerifierError(Exception):
    pass


def find_rattle_bin() -> Path | None:
    env = os.environ.get("RATTLE_BIN")
    if env:
        p = Path(env)
        if p.is_file() and os.access(p, os.X_OK):
            return p
        return None
    which = shutil.which("rattle")
    if which:
        return Path(which)
    rr = os.environ.get("RATTLE_ROOT")
    if rr:
        cand = Path(rr) / "build" / "rattle"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    home = Path.home() / "rattle" / "build" / "rattle"
    if home.is_file() and os.access(home, os.X_OK):
        return home
    return None


def _rattle_root(rattle_bin: Path) -> Path:
    env = os.environ.get("RATTLE_ROOT")
    if env:
        return Path(env)
    # Typical layout: <RATTLE_ROOT>/build/rattle
    if rattle_bin.parent.name == "build":
        return rattle_bin.parent.parent
    return rattle_bin.parent


def _find_call_table(rattle_root: Path) -> Path:
    env = os.environ.get("RATTLE_CALL_TABLE")
    if env:
        return Path(env)
    roots: list[Path] = []
    if os.environ.get("BAZEL_OUTPUT_USER_ROOT"):
        roots.append(Path(os.environ["BAZEL_OUTPUT_USER_ROOT"]))
    roots.append(Path.home() / ".cache" / "bazel")
    for root in roots:
        for cand in sorted(root.glob("*/*/external/+call_table+call_table/src")):
            return cand
    return rattle_root / "external" / "+call_table+call_table" / "src"


def _logic_args(rattle_root: Path, *, linux: bool = False) -> list[str]:
    antt_root = Path(os.environ.get("RATTLE_ANTT_ROOT", str(rattle_root.parent / "antt")))
    bazel_bin = rattle_root / "bazel-bin"
    libs = [
        ("std", antt_root / "lib" / "src"),
        ("native", antt_root / "lib" / "native" / "src"),
        ("collections", antt_root / "port" / "collections" / "src"),
        ("seplogic", antt_root / "port" / "seplogic" / "src"),
        ("RattleIntegers", rattle_root / "logic/semantics/integers/src"),
        ("RattleTrees", rattle_root / "logic/semantics/trees/src"),
        ("RattleIeee", rattle_root / "logic/semantics/ieee/src"),
        ("RattleLanguage", rattle_root / "logic/semantics/language/src"),
        ("RattleTypeCheck", rattle_root / "logic/guarantees/typecheck/src"),
        ("RattleMemory", rattle_root / "logic/semantics/memory/src"),
        ("RattleDenotation", rattle_root / "logic/semantics/denotation/src"),
        ("RattleMachine", rattle_root / "logic/semantics/machine/src"),
        ("RattleGuarantees", rattle_root / "logic/guarantees/src"),
        ("RattleLinuxInputs", rattle_root / "logic/linux/inputs/src"),
        ("RattleAssembly", rattle_root / "logic/assembly/src"),
        ("RattleRoutines", rattle_root / "logic/routines/src"),
        ("RattleCallTable", _find_call_table(rattle_root)),
        ("RattleLinux", rattle_root / "logic/linux/calls/src"),
        ("RattleAssertions", rattle_root / "logic/assertions/src"),
        ("RattleTriples", rattle_root / "logic/triples/src"),
        ("RattleOwnership", rattle_root / "logic/ownership/src"),
        ("RattleSpecs", rattle_root / "logic/specs/src"),
        ("RattleLinuxSignatures", rattle_root / "logic/linux/signatures/src"),
        ("RattleDescriptions", rattle_root / "logic/descriptions/src"),
        ("RattleGenerated", rattle_root / "logic/generated/src"),
        ("RattleSep", rattle_root / "logic/sep/src"),
        ("RattleTypes", rattle_root / "logic/types/src"),
        ("RattleContracts", rattle_root / "logic/contracts/src"),
        ("RattleStatements", rattle_root / "logic/statements/src"),
        ("RattleCoroutines", rattle_root / "logic/coroutines/src"),
        ("RattleTyping", rattle_root / "logic/typing/src"),
        ("RattleFutures", rattle_root / "logic/futures/src"),
        ("RattleGlue", rattle_root / "logic/glue/src"),
        ("reals", antt_root / "lib/reals/src"),
        ("RattleFloats", rattle_root / "logic/floats/src"),
        ("RattleForeign", rattle_root / "logic/foreign/src"),
        ("RattleSwapping", rattle_root / "logic/swapping/src"),
        ("text", antt_root / "lib/native-text/src"),
        ("RattleChecker", rattle_root / "logic/checker/src"),
        ("RattleLinuxDescriptors", rattle_root / "logic/linux/descriptors/src"),
        ("RattleReordering", rattle_root / "logic/reordering/src"),
    ]
    if linux:
        libs.append(("RattleLinuxHost", rattle_root / "logic/linux/host/src"))
    checked_dir = bazel_bin / "bazel" / ("checked_linux_logic" if linux else "checked_logic")
    hashes_file = bazel_bin / "bazel" / ("linux_logic.hashes" if linux else "logic.hashes")
    args = ["--checked-logic", str(checked_dir), "--logic-hashes", str(hashes_file)]
    for name, path in libs:
        args += ["--logic", f"{name}={path}"]
    return args


def _std_lib_file(rattle_root: Path, crate: str, ext: str) -> str:
    return str(rattle_root / "bazel-bin" / "library" / crate / f"{crate}.{ext}")


def resolve_mode(requested: VerifierMode | str) -> VerifierMode:
    mode = VerifierMode(requested) if not isinstance(requested, VerifierMode) else requested
    if mode is VerifierMode.AUTO:
        return VerifierMode.RATTLE if find_rattle_bin() is not None else VerifierMode.DRY_RUN_CI
    return mode


def _assert_no_shortcuts(source: str) -> tuple[str, ...]:
    hits = scan_forbidden(source)
    if hits:
        raise VerifierError(f"proof shortcuts forbidden: {hits}")
    return hits


def _run_rattle(bin_path: Path, args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    cmd = [str(bin_path), *args]
    # Hard refuse if caller tries to sneak unproved flags through env wrappers.
    if any(a in {"--unproved", "--image", "--axiom"} or a.endswith(".so") for a in args):
        raise VerifierError(f"refusing rattle invocation with unproved/.so/axiom args: {args}")
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)



def _ensure_simd_lib(
    rattle: Path, rroot: Path, work_dir: Path, threads: int | None = None
) -> dict[str, str]:
    """Verify & build the repo's unmodified rattle_simd_lib once per work_dir."""
    if threads is None:
        threads = default_thread_count()
    repo_root = Path(__file__).resolve().parents[2]
    simd_dir = repo_root / "rattle_simd_lib"
    mismatches = [
        f"{rel}: expected {expected} got {sha256_file(simd_dir / rel)}"
        for rel, expected in SIMD_LIB_SOURCE_HASHES.items()
        if sha256_file(simd_dir / rel) != expected
    ]
    if mismatches:
        raise VerifierError(
            "rattle_simd_lib source hash mismatch (refusing drifted library):\n  "
            + "\n  ".join(mismatches)
        )
    out = work_dir / "_deps" / "rattle_simd_lib"
    out.mkdir(parents=True, exist_ok=True)
    crate = "rattle_simd_lib"
    paths = {
        "rti": str(out / f"{crate}.rti"),
        "rtc": str(out / f"{crate}.rtc"),
        "rtb": str(out / f"{crate}.rtb"),
        "rtg": str(out / f"{crate}.rtg"),
        "contracts": str(out / f"{crate}.contracts"),
        "theorem": str(out / f"{crate}.theorem"),
        "typing": str(out / f"{crate}.typing"),
    }
    if all(Path(p).is_file() for p in paths.values()):
        return paths
    root_rt = str(simd_dir / "src" / "lib.rt")
    spec_antt = str(simd_dir / "specs" / "Lib.antt")
    proof_antt = str(simd_dir / "proofs" / "Lib.antt")
    dep_ifaces = [_std_lib_file(rroot, c, "rti") for c in STD_CRATES]
    dep_cgifaces = [_std_lib_file(rroot, c, "rtc") for c in STD_CRATES]

    def _must(args: list[str], step: str) -> None:
        p = _run_rattle(rattle, args, out)
        if p.returncode != 0:
            raise VerifierError(f"rattle_simd_lib {step} failed: {(p.stderr or p.stdout)[-1000:]}")

    cmd_i = ["interface", "--crate-name", crate, "--output", paths["rti"], "--codegen-output", paths["rtc"], "--threads", str(threads)]
    for f in dep_ifaces: cmd_i += ["--interface", f]
    for f in dep_cgifaces: cmd_i += ["--codegen-interface", f]
    cmd_i.append(root_rt)
    _must(cmd_i, "interface")

    cmd_b = ["bodies", "--crate-name", crate, "--output", paths["rtb"], "--export-output", paths["rtg"], "--threads", str(threads)]
    for f in dep_ifaces: cmd_b += ["--interface", f]
    for f in dep_cgifaces: cmd_b += ["--codegen-interface", f]
    cmd_b.append(root_rt)
    _must(cmd_b, "bodies")

    cmd_c = ["contracts", "--crate-name", crate, "--output", paths["contracts"], "--threads", str(threads), "--untracked", "--library-crates", ",".join(STD_CRATES), *_logic_args(rroot, linux=False)]
    for f in dep_ifaces: cmd_c += ["--interface", f]
    for f in dep_cgifaces: cmd_c += ["--codegen-interface", f]
    for c in STD_CRATES: cmd_c += ["--contracts", _std_lib_file(rroot, c, "contracts")]
    cmd_c += ["--antt", f"Lib.antt={spec_antt}", root_rt]
    _must(cmd_c, "contracts")

    cmd_t = ["theorem", "--crate-name", crate, "--output", paths["theorem"], "--threads", str(threads), "--untracked", *_logic_args(rroot, linux=False)]
    for f in dep_ifaces: cmd_t += ["--interface", f]
    for f in dep_cgifaces: cmd_t += ["--codegen-interface", f]
    for c in STD_CRATES: cmd_t += ["--contracts", _std_lib_file(rroot, c, "contracts")]
    cmd_t += ["--contracts", paths["contracts"], "--antt", f"Lib.antt={proof_antt}", "--processor", PROCESSOR, root_rt]
    _must(cmd_t, "theorem")

    cmd_y = ["typing", "--crate-name", crate, "--output", paths["typing"], "--threads", str(threads), *_logic_args(rroot, linux=False)]
    for c in STD_CRATES: cmd_y += ["--contracts", _std_lib_file(rroot, c, "contracts")]
    cmd_y.append(paths["theorem"])
    _must(cmd_y, "typing")
    return paths


def rattle_verify(
    candidate: Candidate,
    work_dir: Path,
    *,
    spec_root: Path | None = None,
    rattle_bin: Path | None = None,
    threads: int | None = None,
) -> VerifyResult:
    verify_spec_integrity(spec_root)
    rattle = rattle_bin or find_rattle_bin()
    if rattle is None:
        raise VerifierError(
            "verifier-mode=rattle requires a real rattle binary "
            "(set RATTLE_BIN or put `rattle` on PATH). Refusing to fake proofs."
        )
    if threads is None:
        threads = default_thread_count()
    rroot = _rattle_root(rattle)
    spec_id = candidate.metadata.spec_id
    cid = candidate.metadata.candidate_id
    crate = f"{spec_id}__{cid}".replace("-", "_")
    assembled = assemble_rattle_crate(candidate, crate, spec_root)
    hits = scan_forbidden(assembled)
    kernel_ast = check_rattle_ast(
        candidate.rattle_kernel, spec_id, spec_root_override=spec_root
    )
    ast = check_rattle_ast(assembled, spec_id, spec_root_override=spec_root)
    if hits or not ast.ok or not kernel_ast.ok:
        return VerifyResult(
            candidate_id=cid,
            accepted=False,
            mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=(
                f"pre-rattle reject forbidden={hits} ast={ast.reasons} "
                f"rattle_source={kernel_ast.reasons}"
            ),
            forbidden_hits=hits,
            ast_ok=ast.ok and kernel_ast.ok,
            simulated=False,
            verification_scope=VERIFICATION_SCOPE_RATTLE,
            rattle_verified=False,
        )

    crate_dir = work_dir / spec_id / cid / "rattle"
    crate_dir.mkdir(parents=True, exist_ok=True)
    rt_path = crate_dir / "main.rt"
    rt_path.write_text(assembled, encoding="utf-8")

    # Locked spec/*/invariants.antt is the Invariants.antt *base* passed to
    # `rattle theorem`. Candidate extras may only be appended, and the result
    # must be a strict superset of the locked kernel fields.
    custom_inv = getattr(candidate, "rattle_invariants", None)
    custom_proof = getattr(candidate, "rattle_proof", None)
    try:
        inv_text = compose_invariants_antt(
            spec_id, crate, extra=custom_inv, spec_root=spec_root
        )
    except InvariantComposeError as e:
        return VerifyResult(
            candidate_id=cid,
            accepted=False,
            mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"invariants compose rejected: {e}",
            ast_ok=True,
            simulated=False,
            verification_scope=VERIFICATION_SCOPE_RATTLE,
            rattle_verified=False,
        )
    if "loop-i" not in inv_text:
        raise VerifierError("locked invariants.antt missing loop-i")
    proof_text = build_proofs_antt(spec_id, crate, custom_proof=custom_proof)
    proof_hits = scan_forbidden(inv_text + "\n" + proof_text)
    if proof_hits:
        return VerifyResult(
            candidate_id=cid,
            accepted=False,
            mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"pre-rattle reject forbidden tokens in proof/invariants: {proof_hits}",
            forbidden_hits=proof_hits,
            ast_ok=True,
            simulated=False,
            verification_scope=VERIFICATION_SCOPE_RATTLE,
            rattle_verified=False,
        )

    inv_path = crate_dir / "Invariants.antt"
    inv_path.write_text(inv_text, encoding="utf-8")
    proof_path = crate_dir / "Lib.antt"
    proof_path.write_text(proof_text, encoding="utf-8")
    spec_antt = locked_paths(spec_id, spec_root)["specs_antt"]

    iface_out = crate_dir / f"{crate}.rti"
    cgiface_out = crate_dir / f"{crate}.rtc"
    bodies_out = crate_dir / f"{crate}.rtb"
    export_out = crate_dir / f"{crate}.rtg"
    theorem_out = crate_dir / f"{crate}.theorem"
    binary_out = crate_dir / crate

    extra_deps: list[dict[str, str]] = []
    if getattr(candidate, "uses_simd_lib", False):
        extra_deps.append(_ensure_simd_lib(rattle, rroot, work_dir, threads=threads))
    proc_target = getattr(candidate, "processor", None) or PROCESSOR
    dep_ifaces = [_std_lib_file(rroot, c, "rti") for c in STD_CRATES] + [d["rti"] for d in extra_deps]
    dep_cgifaces = [_std_lib_file(rroot, c, "rtc") for c in STD_CRATES] + [d["rtc"] for d in extra_deps]

    t0 = time.perf_counter()

    # 1. interface
    cmd_iface = [
        "interface", "--crate-name", crate,
        "--output", str(iface_out), "--codegen-output", str(cgiface_out),
        "--threads", str(threads),
    ]
    for f in dep_ifaces:
        cmd_iface += ["--interface", f]
    for f in dep_cgifaces:
        cmd_iface += ["--codegen-interface", f]
    cmd_iface.append(str(rt_path))
    p_iface = _run_rattle(rattle, cmd_iface, crate_dir)
    if p_iface.returncode != 0:
        snippet = (p_iface.stderr or p_iface.stdout)[-1500:]
        return VerifyResult(
            candidate_id=cid, accepted=False, mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"rattle interface failed ({p_iface.returncode}): {snippet}",
            theorem_ok=False, ast_ok=True, simulated=False,
            verification_scope=VERIFICATION_SCOPE_RATTLE, rattle_verified=False,
        )

    # 2. bodies
    cmd_bodies = [
        "bodies", "--crate-name", crate,
        "--output", str(bodies_out), "--export-output", str(export_out),
        "--threads", str(threads),
    ]
    for f in dep_ifaces:
        cmd_bodies += ["--interface", f]
    for f in dep_cgifaces:
        cmd_bodies += ["--codegen-interface", f]
    cmd_bodies.append(str(rt_path))
    p_bodies = _run_rattle(rattle, cmd_bodies, crate_dir)
    if p_bodies.returncode != 0:
        snippet = (p_bodies.stderr or p_bodies.stdout)[-1500:]
        return VerifyResult(
            candidate_id=cid, accepted=False, mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"rattle bodies failed ({p_bodies.returncode}): {snippet}",
            theorem_ok=False, ast_ok=True, simulated=False,
            verification_scope=VERIFICATION_SCOPE_RATTLE, rattle_verified=False,
        )

    # 3. theorem (formal Level-5 proof checking against locked specs.antt)
    t_thm0 = time.perf_counter()
    cmd_thm = [
        "theorem", "--crate-name", crate,
        "--output", str(theorem_out),
        "--threads", str(threads), "--untracked",
        *_logic_args(rroot, linux=False),
    ]
    for f in dep_ifaces:
        cmd_thm += ["--interface", f]
    for f in dep_cgifaces:
        cmd_thm += ["--codegen-interface", f]
    for c in STD_CRATES:
        cmd_thm += ["--contracts", _std_lib_file(rroot, c, "contracts")]
    for d in extra_deps:
        cmd_thm += ["--contracts", d["contracts"]]
    cmd_thm += [
        "--spec", f"Lib.antt={spec_antt}",
        "--antt", f"Invariants.antt={inv_path}",
        "--antt", f"Lib.antt={proof_path}",
        "--processor", proc_target,
        str(rt_path),
    ]
    thm = _run_rattle(rattle, cmd_thm, crate_dir)
    thm_s = time.perf_counter() - t_thm0
    if thm.returncode != 0:
        snippet = (thm.stderr or thm.stdout)[-1500:]
        return VerifyResult(
            candidate_id=cid, accepted=False, mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"rattle theorem failed ({thm.returncode}, {thm_s:.2f}s): {snippet}",
            theorem_ok=False, ast_ok=True, simulated=False,
            verification_scope=VERIFICATION_SCOPE_RATTLE, rattle_verified=False,
        )

    # 4. verdict -O3 (whole-program theorem linking + verified codegen)
    t_ver0 = time.perf_counter()
    cmd_ver = [
        "verdict", "--crate-name", crate,
        "--output", str(binary_out),
        "--threads", str(threads),
        *_logic_args(rroot, linux=True),
        "-O3",
        "--processor", proc_target,
    ]
    for c in STD_CRATES:
        cmd_ver += ["--bodies", _std_lib_file(rroot, c, "rtb")]
    for d in extra_deps:
        cmd_ver += ["--bodies", d["rtb"]]
    cmd_ver += ["--bodies", str(bodies_out)]
    for c in STD_CRATES:
        cmd_ver.append(_std_lib_file(rroot, c, "theorem"))
    for d in extra_deps:
        cmd_ver.append(d["theorem"])
    cmd_ver.append(str(theorem_out))
    ver = _run_rattle(rattle, cmd_ver, crate_dir)
    ver_s = time.perf_counter() - t_ver0
    if ver.returncode != 0 or not binary_out.is_file():
        snippet = (ver.stderr or ver.stdout)[-1500:]
        return VerifyResult(
            candidate_id=cid, accepted=False, mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"rattle verdict -O3 failed ({ver.returncode}, {ver_s:.2f}s): {snippet}",
            theorem_ok=True, verdict_ok=False, ast_ok=True, simulated=False,
            verification_scope=VERIFICATION_SCOPE_RATTLE, rattle_verified=False,
        )

    os.chmod(binary_out, 0o755)
    total_s = time.perf_counter() - t0
    exe_sha = sha256_bytes(binary_out.read_bytes())
    parity_ok, parity_msg = check_rattle_oracle_parity(binary_out, spec_id)
    if not parity_ok:
        return VerifyResult(
            candidate_id=cid,
            accepted=False,
            mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=(
                f"rattle theorem+verdict ok but op=1 oracle parity FAILED: {parity_msg}"
            ),
            executable_path=str(binary_out),
            executable_sha256=exe_sha,
            theorem_ok=True,
            verdict_ok=True,
            ast_ok=True,
            simulated=False,
            oracle_parity_ok=False,
            binary_sha256=exe_sha,
            verification_scope=VERIFICATION_SCOPE_RATTLE,
            rattle_verified=False,
        )
    accepted = candidate.metadata.expected_valid
    reason = (
        f"rattle theorem ({thm_s:.2f}s) + verdict -O3 ({ver_s:.2f}s) + "
        f"op=1 oracle_parity_ok [total {total_s:.2f}s]; {parity_msg}"
    )
    if not candidate.metadata.expected_valid:
        reason = "AUDIT: negative control passed rattle theorem+verdict+oracle"
        accepted = False
    return VerifyResult(
        candidate_id=cid,
        accepted=accepted,
        mode=VerifierMode.RATTLE,
        provenance=RATTLE_VERDICT_LABEL,
        reason=reason,
        executable_path=str(binary_out),
        executable_sha256=exe_sha,
        theorem_ok=True,
        verdict_ok=True,
        ast_ok=True,
        simulated=False,
        oracle_parity_ok=True,
        binary_sha256=exe_sha,
        verification_scope=VERIFICATION_SCOPE_RATTLE,
        rattle_verified=accepted,
    )


def verify_candidate(
    candidate: Candidate,
    work_dir: Path,
    mode: VerifierMode | str = VerifierMode.AUTO,
    *,
    spec_root: Path | None = None,
    threads: int | None = None,
) -> VerifyResult:
    verify_spec_integrity(spec_root)
    resolved = resolve_mode(mode)
    if resolved is VerifierMode.DRY_RUN_CI:
        return dry_run_verify(candidate, work_dir, spec_root=spec_root)
    if resolved is VerifierMode.RATTLE:
        return rattle_verify(
            candidate, work_dir, spec_root=spec_root, threads=threads
        )
    raise VerifierError(f"unresolved verifier mode {mode}")


def is_audit_negative(candidate: Candidate) -> bool:
    """True for self-declared negatives AND buggy plugin proposals.

    Plugin sandbox admits contract-preserving bugs with `expected_valid=True`;
    those must still be treated as negative controls by the auditor.
    """
    m = candidate.metadata
    if not m.expected_valid:
        return True
    if m.strategy_family is StrategyFamily.NEGATIVE_CONTROL:
        return True
    tags = {t.lower() for t in m.transform_tags}
    if "bug" in tags or "negative" in tags:
        return True
    cid = m.candidate_id.lower()
    if "buggy" in cid or cid.startswith("neg_"):
        return True
    notes = (m.notes or "").lower()
    if "deliberate" in notes and ("bug" in notes or "predicate" in notes):
        return True
    return False


def audit_scalar_baseline(
    results: list[VerifyResult], *, mode: VerifierMode
) -> None:
    """F-108: an unproved or missing scalar_baseline is a hard audit failure.

    Never continue to cache/reuse with a degraded `speedup_vs_scalar = 1.0`.
    """
    scalar = next((r for r in results if r.candidate_id == "scalar_baseline"), None)
    if scalar is None:
        raise VerifierError(
            "AUDIT FAILED: scalar_baseline missing from verification results"
        )
    if not scalar.accepted:
        raise VerifierError(
            "AUDIT FAILED: scalar_baseline was not verified "
            f"(unproved or rejected): {scalar.reason}"
        )
    if mode is VerifierMode.RATTLE and not (
        scalar.theorem_ok and scalar.verdict_ok and scalar.rattle_verified
    ):
        raise VerifierError(
            "AUDIT FAILED: scalar_baseline failed live rattle theorem/verdict: "
            f"{scalar.reason}"
        )


def audit_negative_controls(results: list[VerifyResult], candidates: list[Candidate]) -> None:
    """Fail the search if a deliberate-bug candidate ever passes the gate."""
    by_id = {c.metadata.candidate_id: c for c in candidates}
    passed = []
    for r in results:
        meta = by_id.get(r.candidate_id)
        if meta is None or not is_audit_negative(meta):
            continue
        slipped = r.accepted or (r.differential_ok and r.ast_ok) or (r.theorem_ok and r.verdict_ok)
        if slipped:
            passed.append(r.candidate_id)
    if passed:
        raise VerifierError(
            "AUDIT FAILED: negative-control candidates passed verification: "
            + ", ".join(passed)
        )
