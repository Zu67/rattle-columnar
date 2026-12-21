"""SIMULATED_CI_ONLY verifier: Rattle AST + reference-C differential.

Never mixed with real `rattle theorem` / `rattle verdict` results.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from rattle_verified_search import SIMULATED_CI_LABEL, VERIFICATION_SCOPE_C_TWIN
from rattle_verified_search.bench.oracle import filtered_affine_oracle, masked_dot_oracle
from rattle_verified_search.bench.workloads import (
    generate_affine_workload,
    generate_reduce_workload,
    killer_affine_workloads,
    killer_reduce_workloads,
)
from rattle_verified_search.spec.lock import sha256_bytes, verify_spec_integrity
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID
from rattle_verified_search.types import Candidate, EntropyClass, VerifyResult, VerifierMode
from rattle_verified_search.verifier.assemble import assemble_rattle_crate, locked_paths
from rattle_verified_search.verifier.ast_check import check_invariants_antt, check_rattle_ast
from rattle_verified_search.verifier.forbidden import scan_forbidden

_GCC = os.environ.get("CC", "gcc")


class DryRunError(Exception):
    pass


def _compile_c(kernel: str, harness: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rvs_cc_") as td:
        kpath = Path(td) / "kernel.c"
        kpath.write_text(kernel, encoding="utf-8")
        cmd = [
            _GCC,
            "-O3",
            "-march=native",
            "-std=c11",
            "-Wall",
            "-Werror=implicit-function-declaration",
            "-o",
            str(dest),
            str(kpath),
            str(harness),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise DryRunError(f"gcc failed ({p.returncode}): {p.stderr[-2000:]}")


def _run_once(binary: Path, payload: bytes) -> bytes:
    p = subprocess.run(
        [str(binary), "once"],
        input=payload,
        capture_output=True,
        check=False,
    )
    if p.returncode != 0:
        raise DryRunError(
            f"{binary} once exited {p.returncode}: {p.stderr[-1000:]!r}"
        )
    return p.stdout


def _diff_affine(binary: Path) -> tuple[bool, str]:
    wls = [
        *killer_affine_workloads(),
        generate_affine_workload(
            size=2048, seed=12345, selectivity=0.25, null_rate=0.2, entropy=EntropyClass.RANDOM
        ),
    ]
    msgs = []
    ok_all = True
    for wl in wls:
        oracle = filtered_affine_oracle(wl.a, wl.b, wl.c, wl.b_valid)
        got = _run_once(binary, wl.to_bytes())
        ok = got == oracle.to_bytes()
        ok_all = ok_all and ok
        msgs.append(f"n={wl.n} sha_got={sha256_bytes(got)} sha_ref={oracle.sha256()} match={ok}")
    return ok_all, "affine_diff " + "; ".join(msgs)


def _diff_reduce(binary: Path) -> tuple[bool, str]:
    wls = [
        *killer_reduce_workloads(),
        generate_reduce_workload(
            size=2048, seed=12345, selectivity=0.25, null_rate=0.2, entropy=EntropyClass.RANDOM
        ),
    ]
    msgs = []
    ok_all = True
    for wl in wls:
        oracle = masked_dot_oracle(wl.a, wl.b, wl.a_valid, wl.b_valid, wl.flags)
        got = _run_once(binary, wl.to_bytes())
        ok = got == oracle.to_bytes()
        ok_all = ok_all and ok
        msgs.append(f"n={wl.n} sha_got={sha256_bytes(got)} sha_ref={oracle.sha256()} match={ok}")
    return ok_all, "reduce_diff " + "; ".join(msgs)


def dry_run_verify(
    candidate: Candidate,
    work_dir: Path,
    *,
    spec_root: Path | None = None,
) -> VerifyResult:
    verify_spec_integrity(spec_root)
    spec_id = candidate.metadata.spec_id
    cid = candidate.metadata.candidate_id
    crate = f"{spec_id}__{cid}".replace("-", "_")
    assembled = assemble_rattle_crate(candidate, crate, spec_root)
    # Strict comment-stripped AST/contract on the Rattle kernel itself — a
    # buggy Rattle source paired with a valid C twin must still be rejected.
    kernel_ast = check_rattle_ast(
        candidate.rattle_kernel, spec_id, spec_root_override=spec_root
    )
    ast = check_rattle_ast(assembled, spec_id, spec_root_override=spec_root)
    inv = locked_paths(spec_id, spec_root)["invariants_antt"].read_text(encoding="utf-8")
    inv_ok = check_invariants_antt(inv)
    forb = scan_forbidden(assembled) + scan_forbidden(candidate.c_kernel)

    ast_ok = kernel_ast.ok and ast.ok and inv_ok and not forb
    reasons: list[str] = []
    if not kernel_ast.ok:
        reasons.extend(f"rattle_source: {r}" for r in kernel_ast.reasons)
    if not ast.ok:
        reasons.extend(ast.reasons)
    if not inv_ok:
        reasons.append("locked invariants.antt missing loop invariant fields")
    if forb:
        reasons.append(f"forbidden: {forb}")

    exe = work_dir / spec_id / cid / "kernel_bin"
    diff_ok = False
    exe_sha = None
    compile_ok = False
    try:
        _compile_c(candidate.c_kernel, locked_paths(spec_id, spec_root)["c_harness"], exe)
        compile_ok = True
        exe_sha = sha256_bytes(exe.read_bytes())
        if spec_id == FILTERED_AFFINE_ID:
            diff_ok, msg = _diff_affine(exe)
        elif spec_id == MASKED_REDUCTION_ID:
            diff_ok, msg = _diff_reduce(exe)
        else:
            msg = f"unknown spec {spec_id}"
        if not diff_ok:
            reasons.append(msg)
        else:
            reasons.append(msg)
    except DryRunError as e:
        reasons.append(str(e))

    expected = candidate.metadata.expected_valid
    # Valid candidates must pass AST + differential. Negative controls must fail
    # differential (or AST, but they still carry the locked contract so AST passes).
    if expected:
        accepted = ast_ok and compile_ok and diff_ok
        if not accepted and not reasons:
            reasons.append("valid candidate failed dry-run gate")
    else:
        if diff_ok:
            accepted = False
            reasons.append(
                "AUDIT: negative control MATCHED the oracle — bug did not fire"
            )
        else:
            accepted = False
            reasons.append("negative control rejected by differential (expected)")

    reason = "; ".join(reasons) if reasons else "ok"
    # Dry-run may accept a C twin, but that MUST NEVER be labeled as Rattle-verified.
    return VerifyResult(
        candidate_id=cid,
        accepted=accepted and expected,
        mode=VerifierMode.DRY_RUN_CI,
        provenance=SIMULATED_CI_LABEL,
        reason=reason,
        executable_path=str(exe) if compile_ok else None,
        executable_sha256=exe_sha,
        theorem_ok=False,
        verdict_ok=False,
        ast_ok=ast_ok,
        differential_ok=diff_ok,
        forbidden_hits=forb,
        simulated=True,
        oracle_parity_ok=diff_ok,
        binary_sha256=exe_sha,
        verification_scope=VERIFICATION_SCOPE_C_TWIN,
        rattle_verified=False,
    )
