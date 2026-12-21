"""Verification gate: rattle theorem + rattle verdict -O3, or dry-run-ci.

In `rattle` mode, proofs are NEVER faked. Missing toolchain is a hard error.
`--unproved`, `.so`, axiom, admit, and unsafe are rejected before any command.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from rattle_verified_search import RATTLE_VERDICT_LABEL, SIMULATED_CI_LABEL
from rattle_verified_search.spec.lock import sha256_bytes, verify_spec_integrity
from rattle_verified_search.types import Candidate, VerifyResult, VerifierMode
from rattle_verified_search.verifier.assemble import (
    assemble_rattle_crate,
    instantiate_invariants,
    locked_paths,
)
from rattle_verified_search.verifier.ast_check import check_rattle_ast
from rattle_verified_search.verifier.dry_run import dry_run_verify
from rattle_verified_search.verifier.forbidden import scan_forbidden

PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"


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
    for cand in (
        Path("/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle"),
        Path.home() / "rattle" / "build" / "rattle",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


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
    if any(a in {"--unproved", "--image"} or a.endswith(".so") for a in args):
        raise VerifierError(f"refusing rattle invocation with unproved/.so args: {args}")
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    return p


def rattle_verify(
    candidate: Candidate,
    work_dir: Path,
    *,
    spec_root: Path | None = None,
    rattle_bin: Path | None = None,
) -> VerifyResult:
    verify_spec_integrity(spec_root)
    rattle = rattle_bin or find_rattle_bin()
    if rattle is None:
        raise VerifierError(
            "verifier-mode=rattle requires a real rattle binary "
            "(set RATTLE_BIN or put `rattle` on PATH). Refusing to fake proofs."
        )
    spec_id = candidate.metadata.spec_id
    cid = candidate.metadata.candidate_id
    crate = f"{spec_id}__{cid}".replace("-", "_")
    assembled = assemble_rattle_crate(candidate, crate, spec_root)
    hits = scan_forbidden(assembled)
    ast = check_rattle_ast(assembled, spec_id)
    if hits or not ast.ok:
        return VerifyResult(
            candidate_id=cid,
            accepted=False,
            mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"pre-rattle reject forbidden={hits} ast={ast.reasons}",
            forbidden_hits=hits,
            ast_ok=ast.ok,
            simulated=False,
        )

    crate_dir = work_dir / spec_id / cid / "rattle"
    crate_dir.mkdir(parents=True, exist_ok=True)
    rt_path = crate_dir / "main.rt"
    rt_path.write_text(assembled, encoding="utf-8")
    inv_path = crate_dir / "Invariants.antt"
    inv_path.write_text(instantiate_invariants(spec_id, crate, spec_root), encoding="utf-8")
    spec_antt = locked_paths(spec_id, spec_root)["specs_antt"]
    theorem_out = crate_dir / f"{crate}.theorem"
    binary_out = crate_dir / crate

    thm = _run_rattle(
        rattle,
        [
            "theorem",
            "--crate-name",
            crate,
            "--output",
            str(theorem_out),
            "--spec",
            f"Lib.antt={spec_antt}",
            "--antt",
            f"Invariants.antt={inv_path}",
            "--processor",
            PROCESSOR,
            str(rt_path),
        ],
        crate_dir,
    )
    theorem_ok = thm.returncode == 0
    if not theorem_ok:
        snippet = (thm.stderr or thm.stdout)[-1500:]
        return VerifyResult(
            candidate_id=cid,
            accepted=False,
            mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"rattle theorem failed ({thm.returncode}): {snippet}",
            theorem_ok=False,
            ast_ok=True,
            simulated=False,
        )

    ver = _run_rattle(
        rattle,
        [
            "verdict",
            "-O3",
            "--crate-name",
            crate,
            "--output",
            str(binary_out),
            "--processor",
            PROCESSOR,
            str(theorem_out),
        ],
        crate_dir,
    )
    verdict_ok = ver.returncode == 0 and binary_out.is_file()
    if not verdict_ok:
        snippet = (ver.stderr or ver.stdout)[-1500:]
        return VerifyResult(
            candidate_id=cid,
            accepted=False,
            mode=VerifierMode.RATTLE,
            provenance=RATTLE_VERDICT_LABEL,
            reason=f"rattle verdict -O3 failed ({ver.returncode}): {snippet}",
            theorem_ok=True,
            verdict_ok=False,
            ast_ok=True,
            simulated=False,
        )

    exe_sha = sha256_bytes(binary_out.read_bytes())
    accepted = candidate.metadata.expected_valid
    reason = "rattle theorem + verdict -O3 ok"
    if not candidate.metadata.expected_valid:
        reason = "AUDIT: negative control passed rattle theorem+verdict"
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
    )


def verify_candidate(
    candidate: Candidate,
    work_dir: Path,
    mode: VerifierMode | str = VerifierMode.AUTO,
    *,
    spec_root: Path | None = None,
) -> VerifyResult:
    verify_spec_integrity(spec_root)
    resolved = resolve_mode(mode)
    if resolved is VerifierMode.DRY_RUN_CI:
        return dry_run_verify(candidate, work_dir, spec_root=spec_root)
    if resolved is VerifierMode.RATTLE:
        return rattle_verify(candidate, work_dir, spec_root=spec_root)
    raise VerifierError(f"unresolved verifier mode {mode}")


def audit_negative_controls(results: list[VerifyResult], candidates: list[Candidate]) -> None:
    """Fail the search if a deliberate-bug candidate ever passes the gate."""
    by_id = {c.metadata.candidate_id: c for c in candidates}
    passed = []
    for r in results:
        meta = by_id.get(r.candidate_id)
        if meta is None or meta.metadata.expected_valid:
            continue
        slipped = r.accepted or (r.differential_ok and r.ast_ok) or (r.theorem_ok and r.verdict_ok)
        if slipped:
            passed.append(r.candidate_id)
    if passed:
        raise VerifierError(
            "AUDIT FAILED: negative-control candidates passed verification: "
            + ", ".join(passed)
        )
