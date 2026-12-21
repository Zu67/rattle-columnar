"""CLI for Track 4 verified automatic optimization search."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rattle_verified_search import PACKAGE_ROOT, __version__, default_thread_count
from rattle_verified_search.bench.oracle import check_acceptance_self_test
from rattle_verified_search.orchestrator import SearchConfig, run_search
from rattle_verified_search.plugins.mock_ai import MockAIProvider
from rattle_verified_search.plugins.protocol import AIStrategyPlugin
from rattle_verified_search.spec.lock import SpecIntegrityError, verify_spec_integrity, write_spec_lock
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

    sub.add_parser("write-lock", help="Rebuild SpecLock from current spec files (authors only)")

    s = sub.add_parser("search", help="Run verified search for one or all specs")
    s.add_argument("--spec", default="all", help="spec id or 'all'")
    s.add_argument(
        "--verifier-mode",
        default="auto",
        choices=[m.value for m in VerifierMode],
        help="auto|rattle|dry-run-ci (rattle NEVER fakes proofs)",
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
            lock = write_spec_lock()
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
                out = run_search(
                    SearchConfig(
                        spec_id=spec_id,
                        work_dir=Path(args.work_dir),
                        cache_path=Path(args.cache_path),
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
                winner = out.report.winner.candidate_id if out.report.winner else None
                all_results = list(out.report.verified) + list(out.report.rejected)
                per_candidate = [v.report_fields() for v in all_results]
                payload = {
                    "spec_id": spec_id,
                    "mode": out.report.mode.value,
                    "provenance": out.report.provenance,
                    "simulated": out.report.simulated,
                    "accepted": [v.candidate_id for v in out.report.verified],
                    "rejected": [v.candidate_id for v in out.report.rejected],
                    "negative_controls_rejected": list(out.report.negative_controls_rejected),
                    "winner": winner,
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
                        }
                        for r in out.reuse
                    ],
                }
                reports.append(payload)
                md_path = Path(args.work_dir) / spec_id / "report.md"
                md_path.parent.mkdir(parents=True, exist_ok=True)
                lines = [
                    f"# Track 4 search report — `{spec_id}`",
                    "",
                    f"- mode: `{out.report.mode.value}`",
                    f"- provenance: `{out.report.provenance}`",
                    f"- simulated: `{out.report.simulated}`",
                    f"- winner: `{winner}`",
                    "",
                    "| candidate | accepted | theorem_ok | verdict_ok | oracle_parity_ok | verification_scope | binary_sha256 |",
                    "|---|---|---|---|---|---|---|",
                ]
                for v in all_results:
                    sha = v.binary_sha256 or v.executable_sha256 or ""
                    lines.append(
                        f"| `{v.candidate_id}` | {v.accepted} | {v.theorem_ok} | "
                        f"{v.verdict_ok} | {v.oracle_parity_ok} | `{v.verification_scope}` | `{sha}` |"
                    )
                md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(json.dumps(reports, indent=2))
            return 0
        return 2
    except SpecIntegrityError as e:
        print(str(e), file=sys.stderr)
        return e.exit_code
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
