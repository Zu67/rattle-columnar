"""CLI for Track 4 verified automatic optimization search."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rattle_verified_search import PACKAGE_ROOT, __version__, default_thread_count
from rattle_verified_search.bench.oracle import check_acceptance_self_test
from rattle_verified_search.cache.store import CacheIntegrityError
from rattle_verified_search.orchestrator import SearchConfig, run_search
from rattle_verified_search.plugins.mock_ai import MockAIProvider
from rattle_verified_search.plugins.protocol import AIStrategyPlugin
from rattle_verified_search.spec.lock import (
    SpecIntegrityError,
    verify_spec_integrity,
    write_spec_lock,
)
from rattle_verified_search.verifier.gate import VerifierError
from rattle_verified_search.verifier.dry_run import DRY_RUN_LIMITATION
from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID, all_spec_ids
from rattle_verified_search.types import VerifierMode


def _json_ready(obj):
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _json_ready(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, tuple):
        return [_json_ready(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "value"):
        return obj.value
    return obj


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rattle_verified_search",
        description="Track 4 — Verified Automatic Optimization Search",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify-lock", help="Verify SpecLock hashes (nonzero exit on tamper)")
    v.add_argument("--spec-root", default=None)

    wl = sub.add_parser(
        "write-lock",
        help="Rebuild SpecLock from current spec files (authors only; refuses overwrite)",
    )
    wl.add_argument("--spec-root", default=None)
    wl.add_argument(
        "--force-reseal",
        action="store_true",
        help="overwrite an existing spec_lock.json (F-100; default is refuse)",
    )

    s = sub.add_parser(
        "search",
        help="Run verified search for one or all specs",
        epilog=DRY_RUN_LIMITATION,
    )
    s.add_argument("--spec", default="all", help="spec id or 'all'")
    s.add_argument(
        "--verifier-mode",
        default="auto",
        choices=[m.value for m in VerifierMode],
        help=(
            "auto|rattle|dry-run-ci. dry-run-ci verifies only the C twin "
            "(c_twin_only) and AST/contract syntax; it cannot reject Rattle "
            "body-semantics bugs. Only --verifier-mode=rattle verifies Rattle code. "
            "rattle NEVER fakes proofs."
        ),
    )
    s.add_argument("--work-dir", default=str(Path(PACKAGE_ROOT) / "work"))
    s.add_argument("--cache-path", default=str(Path(PACKAGE_ROOT) / "work" / "strategy_cache.json"))
    s.add_argument("--warmup", type=int, default=2)
    s.add_argument("--trials", type=int, default=7)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--no-reuse", action="store_true")
    s.add_argument("--with-mock-ai", action="store_true")
    s.add_argument("--spec-root", default=None)
    s.add_argument(
        "--threads",
        type=int,
        default=None,
        help="rattle --threads (default: min(4, cpu_count))",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "verify-lock":
            lock = verify_spec_integrity(args.spec_root)
            print(json.dumps({"ok": True, "files": len(lock.files)}, indent=2))
            for spec_id in all_spec_ids():
                check_acceptance_self_test(spec_id, args.spec_root)
            print("acceptance self-tests: ok")
            return 0
        if args.cmd == "write-lock":
            lock = write_spec_lock(args.spec_root, force=args.force_reseal)
            print(json.dumps({"wrote": True, "files": lock.files}, indent=2))
            return 0
        if args.cmd == "search":
            verify_spec_integrity(args.spec_root)
            specs = list(all_spec_ids()) if args.spec == "all" else [args.spec]
            plugins = (AIStrategyPlugin(MockAIProvider()),) if args.with_mock_ai else ()
            reports = []
            for spec_id in specs:
                if spec_id not in (FILTERED_AFFINE_ID, MASKED_REDUCTION_ID):
                    print(f"unknown spec {spec_id}", file=sys.stderr)
                    return 2
                threads = args.threads if args.threads is not None else default_thread_count()
                work_dir = Path(args.work_dir).resolve()
                cache_path = Path(args.cache_path).resolve()
                out = run_search(
                    SearchConfig(
                        spec_id=spec_id,
                        work_dir=work_dir,
                        cache_path=cache_path,
                        mode=VerifierMode(args.verifier_mode),
                        warmup=args.warmup,
                        trials=args.trials,
                        seed=args.seed,
                        plugins=plugins,
                        spec_root=args.spec_root,
                        run_reuse=not args.no_reuse,
                        threads=threads,
                    )
                )
                if out.report.simulated:
                    print(DRY_RUN_LIMITATION, file=sys.stderr)
                winner = out.report.winner.candidate_id if out.report.winner else None
                all_results = list(out.report.verified) + list(out.report.rejected)
                per_candidate = [v.report_fields() for v in all_results]
                native_cc = dict(out.report.native_compiler or {})
                bench_rows = [
                    {
                        "candidate_id": b.candidate_id,
                        "n": b.workload_signature.get("size"),
                        "p50_ns": b.stats.p50_ns,
                        "p50_ms": b.stats.p50_ns / 1e6,
                        "gb_per_s": b.stats.gb_per_s,
                        "mrows_per_s": b.stats.mrows_per_s,
                        "parity_ok": b.parity_ok,
                        "compiler": b.compiler,
                        "compiler_version": b.compiler_version,
                        "compiler_flags": list(b.compiler_flags),
                        "provenance": b.provenance,
                    }
                    for b in out.report.bench
                ]
                payload = {
                    "spec_id": spec_id,
                    "mode": out.report.mode.value,
                    "provenance": out.report.provenance,
                    "simulated": out.report.simulated,
                    "dry_run_limitation": DRY_RUN_LIMITATION if out.report.simulated else None,
                    "accepted": [v.candidate_id for v in out.report.verified],
                    "rejected": [v.candidate_id for v in out.report.rejected],
                    "negative_controls_rejected": list(out.report.negative_controls_rejected),
                    "winner": winner,
                    "native_compiler": native_cc,
                    "bench": bench_rows,
                    "plugin_admitted": list(out.plugin_admitted),
                    "plugin_rejected": list(out.plugin_rejected),
                    "candidates": per_candidate,
                    "reuse": [
                        {
                            "cache_hit": r.cache_hit,
                            "key": r.cache_key,
                            "id": r.reused_candidate_id,
                            "parity_ok": r.parity_ok,
                            "speedup_vs_scalar": r.speedup_vs_scalar,
                            "notes": r.notes,
                        }
                        for r in out.reuse
                    ],
                }
                reports.append(payload)
                md_path = work_dir / spec_id / "report.md"
                md_path.parent.mkdir(parents=True, exist_ok=True)
                lines = [
                    f"# Track 4 search report — `{spec_id}`",
                    "",
                    f"- mode: `{out.report.mode.value}`",
                    f"- provenance: `{out.report.provenance}`",
                    f"- simulated: `{out.report.simulated}`",
                    f"- winner: `{winner}`",
                ]
                if out.report.simulated:
                    lines += ["", f"> {DRY_RUN_LIMITATION}", ""]
                if native_cc:
                    flags = " ".join(str(x) for x in native_cc.get("flags") or ())
                    lines += [
                        f"- native baseline compiler: `{native_cc.get('compiler')}` "
                        f"`{flags}` (`{native_cc.get('version')}`)",
                        "",
                    ]
                lines += [
                    "| candidate | accepted | theorem_ok | verdict_ok | oracle_parity_ok | verification_scope | binary_sha256 |",
                    "|---|---|---|---|---|---|---|",
                ]
                for v in all_results:
                    sha = v.binary_sha256 or v.executable_sha256 or ""
                    lines.append(
                        f"| `{v.candidate_id}` | {v.accepted} | {v.theorem_ok} | "
                        f"{v.verdict_ok} | {v.oracle_parity_ok} | `{v.verification_scope}` | `{sha}` |"
                    )
                lines += [
                    "",
                    "## Bench (includes native GCC/Clang `-O3 -march=native` baseline)",
                    "",
                    "| candidate | n | p50_ns | ms | GB/s | compiler | flags | provenance |",
                    "|---|---|---|---|---|---|---|---|",
                ]
                for b in out.report.bench:
                    flags = " ".join(b.compiler_flags) if b.compiler_flags else ""
                    n = b.workload_signature.get("size", "")
                    ms = b.stats.p50_ns / 1e6
                    lines.append(
                        f"| `{b.candidate_id}` | {n} | {b.stats.p50_ns:.0f} | {ms:.3f} | "
                        f"{b.stats.gb_per_s:.3f} | `{b.compiler or ''}` | `{flags}` | `{b.provenance}` |"
                    )
                md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(json.dumps(reports, indent=2))
            return 0
        return 2
    except SpecIntegrityError as e:
        print(str(e), file=sys.stderr)
        return e.exit_code
    except CacheIntegrityError as e:
        # F-112: pre-bench / cache digest mismatch is a hard audit failure.
        # Do not emit a verified winner, speedup, or report.md.
        print(str(e), file=sys.stderr)
        return 2
    except VerifierError as e:
        print(str(e), file=sys.stderr)
        return 2
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
