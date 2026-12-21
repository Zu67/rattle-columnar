#!/usr/bin/env python3
"""Track 1 harness: randomized (workload × dataset × impl) cells, stats, parity, RSS.

Usage:
  python3 rattle_native_bench/harness/run.py --smoke
  python3 rattle_native_bench/harness/run.py --full
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from rattle_native_bench.baselines.engines.impls import (  # noqa: E402
    _engine_versions,
    available_engines,
)
from rattle_native_bench.datasets.format import WORKLOADS, load_dataset  # noqa: E402
from rattle_native_bench.datasets.generators import write_generated  # noqa: E402
from rattle_native_bench.harness.build import build_all  # noqa: E402
from rattle_native_bench.harness.parity import check_blob, oracle_digest  # noqa: E402
from rattle_native_bench.harness.perfutil import parse_perf, perf_available, wrap_perf  # noqa: E402
from rattle_native_bench.harness.render_report import render_markdown  # noqa: E402
from rattle_native_bench.harness.stats import summarize, throughput  # noqa: E402
from rattle_native_bench.workloads.oracle import ORACLE_VERSION  # noqa: E402

BENCH = Path(__file__).resolve().parents[1]


def _impls(builds: dict) -> list[dict]:
    """Each impl: name, argv-prefix factory, kind."""
    impls = []

    def add_bin(name: str, path: str | None, extra: list[str] | None = None):
        if path and Path(path).is_file():
            impls.append({
                "name": name,
                "kind": "native",
                "path": path,
                "extra": extra or [],
            })

    b = builds
    for key in (
        "c_gcc_autovec",
        "c_gcc_avx2",
        "c_gcc_avx512",
        "c_clang_autovec",
        "c_clang_avx2",
        "c_clang_avx512",
        "cpp_gcc",
        "cpp_clang",
    ):
        rec = b.get(key) or {}
        add_bin(key, rec.get("path"))

    rust = b.get("rust") or {}
    if rust.get("ok") and rust.get("path"):
        for isa in ("scalar", "avx2", "avx512"):
            impls.append({
                "name": f"rust_{isa}",
                "kind": "native",
                "path": rust["path"],
                "extra": ["--isa", isa],
            })

    runner = BENCH / "baselines/engines/runner.py"
    for eng in available_engines():
        impls.append({
            "name": f"engine_{eng}",
            "kind": "engine",
            "path": str(runner),
            "engine": eng,
            "extra": [],
        })

    # Rattle binaries, if previously verified.
    for label, rel in (
        ("rattle_scalar", "baselines/rattle/work/scalar/track1_rattle_scalar"),
        ("rattle_simd", "baselines/rattle/work/simd/track1_rattle_simd"),
    ):
        p = BENCH / rel
        if p.is_file():
            impls.append({"name": label, "kind": "rattle", "path": str(p), "extra": []})

    return impls


def _run_native(impl: dict, workload: str, ds_path: Path, out_path: Path, warmup: int, trials: int) -> dict:
    if impl["kind"] == "engine":
        cmd = [
            sys.executable, impl["path"],
            "--engine", impl["engine"],
            "--workload", workload,
            "--dataset", str(ds_path),
            "--output", str(out_path),
            "--warmup", str(warmup),
            "--trials", str(trials),
        ]
    elif impl["kind"] == "rattle":
        # Rattle workers speak the stdin protocol; a thin adapter is invoked.
        cmd = [
            sys.executable, str(BENCH / "harness/rattle_adapter.py"),
            "--bin", impl["path"],
            "--workload", workload,
            "--dataset", str(ds_path),
            "--output", str(out_path),
            "--warmup", str(warmup),
            "--trials", str(trials),
        ]
    else:
        cmd = [
            impl["path"],
            "--workload", workload,
            "--dataset", str(ds_path),
            "--output", str(out_path),
            "--warmup", str(warmup),
            "--trials", str(trials),
            *impl.get("extra", []),
        ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO) + os.pathsep + env.get("PYTHONPATH", "")
    pcmd, perf_path = wrap_perf(cmd)
    p = subprocess.run(pcmd, capture_output=True, text=True, env=env, timeout=180)
    rec: dict = {
        "returncode": p.returncode,
        "stderr": (p.stderr or "")[-1000:],
        "perf": parse_perf(perf_path),
    }
    if perf_path:
        try:
            perf_path.unlink()
        except OSError:
            pass
    stdout = (p.stdout or "").strip().splitlines()
    payload = None
    for line in reversed(stdout):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    rec["json"] = payload
    if p.returncode != 0 and not payload:
        rec["status"] = "FAIL"
        rec["reason"] = rec["stderr"][:400] or f"exit {p.returncode}"
        return rec
    if payload and payload.get("status") == "SKIPPED":
        rec["status"] = "SKIPPED"
        rec["reason"] = payload.get("reason", "skipped")
        return rec
    rec["status"] = "ok"
    rec["samples_ns"] = (payload or {}).get("ns") or []
    rec["vmhwm_kb"] = (payload or {}).get("vmhwm_kb")
    rec["ru_maxrss_kb"] = (payload or {}).get("ru_maxrss_kb")
    rec["isa"] = (payload or {}).get("isa")
    rec["inflater"] = (payload or {}).get("inflater")
    return rec


def _cell_id(workload: str, dataset: str, impl: str) -> str:
    return f"{workload}|{dataset}|{impl}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="small n, few trials")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--seed", type=int, default=0xC0FFEE)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--page-rows", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--workloads", default=None, help="comma-separated subset")
    ap.add_argument("--kinds", default=None, help="comma-separated dataset kinds")
    args = ap.parse_args()

    smoke = args.smoke or not args.full
    n = args.n if args.n is not None else (512 if smoke else 1_048_576)
    page_rows = args.page_rows if args.page_rows is not None else (256 if smoke else 2048)
    warmup = args.warmup if args.warmup is not None else (1 if smoke else 5)
    trials = args.trials if args.trials is not None else (3 if smoke else 15)
    n_boot = 200 if smoke else 2000

    workloads = tuple(args.workloads.split(",")) if args.workloads else WORKLOADS
    kinds = tuple(args.kinds.split(",")) if args.kinds else None

    results: dict = {
        "oracle_version": ORACLE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "python": sys.version.split()[0],
        },
        "config": {
            "smoke": smoke,
            "n": n,
            "page_rows": page_rows,
            "warmup": warmup,
            "trials": trials,
            "seed": args.seed,
            "n_boot": n_boot,
        },
        "engines": _engine_versions(),
        "cells": [],
        "skipped": [],
        "parity_failures": [],
    }
    ok_perf, perf_msg = perf_available()
    results["perf"] = {"available": ok_perf, "detail": perf_msg}

    if not args.skip_build:
        build_all(results)
    else:
        # Reconstruct paths from previous layout.
        results["builds"] = {}
        c_build = BENCH / "baselines/c/build"
        cpp_build = BENCH / "baselines/cpp/build"
        for name in ("c_gcc_autovec", "c_gcc_avx2", "c_gcc_avx512",
                     "c_clang_autovec", "c_clang_avx2", "c_clang_avx512"):
            p = c_build / name
            results["builds"][name] = {"ok": p.is_file(), "path": str(p) if p.is_file() else None}
        for name in ("cpp_gcc", "cpp_clang"):
            p = cpp_build / name
            results["builds"][name] = {"ok": p.is_file(), "path": str(p) if p.is_file() else None}
        rust = BENCH / "baselines/rust/target/release/rattle_native_bench"
        results["builds"]["rust"] = {"ok": rust.is_file(), "path": str(rust) if rust.is_file() else None}

    impls = _impls(results["builds"])
    results["implementations"] = [i["name"] for i in impls]

    ds_dir = BENCH / "results" / ("datasets_smoke" if smoke else "datasets_full")
    paths = write_generated(ds_dir, n=n, page_rows=page_rows, kinds=kinds)
    datasets = {p.stem.rsplit("_n", 1)[0]: p for p in paths}

    cells = []
    for wl in workloads:
        for dname, dpath in datasets.items():
            for impl in impls:
                cells.append((wl, dname, dpath, impl))
    rng = random.Random(args.seed)
    order = list(range(len(cells)))
    rng.shuffle(order)
    results["execution_order"] = [
        _cell_id(cells[i][0], cells[i][1], cells[i][3]["name"]) for i in order
    ]
    # Reproducibility: the shuffled order is a permutation of all cells.
    results["order_is_permutation"] = sorted(results["execution_order"]) == sorted(
        _cell_id(w, d, i["name"]) for w, d, _, i in cells
    )

    # Preload datasets + oracles.
    loaded = {name: load_dataset(path) for name, path in datasets.items()}
    oracles: dict[tuple[str, str], bytes] = {}
    for wl in workloads:
        for dname, ds in loaded.items():
            oracles[(wl, dname)] = oracle_digest(wl, ds)[0]

    tmp = Path(tempfile.mkdtemp(prefix="rnb_"))
    abort_parity = False
    for idx in order:
        wl, dname, dpath, impl = cells[idx]
        cell_name = _cell_id(wl, dname, impl["name"])
        outp = tmp / f"{idx}.bin"
        rec = {
            "id": cell_name,
            "workload": wl,
            "dataset": dname,
            "impl": impl["name"],
        }
        try:
            runrec = _run_native(impl, wl, dpath, outp, warmup, trials)
        except subprocess.TimeoutExpired:
            rec["status"] = "TIMEOUT"
            results["cells"].append(rec)
            continue
        rec.update({k: runrec.get(k) for k in (
            "status", "reason", "samples_ns", "vmhwm_kb", "ru_maxrss_kb",
            "isa", "inflater", "perf", "returncode",
        )})
        if runrec.get("status") == "SKIPPED":
            results["skipped"].append(cell_name)
            results["cells"].append(rec)
            continue
        if runrec.get("status") != "ok" or not outp.is_file():
            rec["status"] = rec.get("status") or "FAIL"
            results["cells"].append(rec)
            continue
        got = outp.read_bytes()
        expected = oracles[(wl, dname)]
        par = check_blob(got, expected)
        rec["parity"] = par
        if not par["ok"]:
            rec["status"] = "PARITY_FAIL"
            results["parity_failures"].append(cell_name)
            abort_parity = True
        else:
            rec["status"] = "PASS"
            stats = summarize(runrec.get("samples_ns") or [], n_boot=n_boot, seed=args.seed + idx)
            ds = loaded[dname]
            thr = throughput(stats["p50_ns"], ds.input_bytes(), ds.n)
            rec["stats"] = stats
            rec["throughput"] = thr
        results["cells"].append(rec)
        if abort_parity:
            # Flag loudly but continue remaining cells so the report is complete.
            pass

    out_json = args.out or (BENCH / "results" / ("track1_results_smoke.json" if smoke else "track1_results.json"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Keep the name the spec asked for on non-smoke runs.
    if not smoke:
        canonical = BENCH / "results" / "track1_results.json"
        out_json = canonical
    out_json.write_text(json.dumps(results, indent=2, default=str))
    md = render_markdown(results)
    md_path = out_json.with_suffix(".md")
    md_path.write_text(md)
    print(f"Wrote {out_json}")
    print(f"Wrote {md_path}")
    print(f"cells={len(results['cells'])} PASS={sum(1 for c in results['cells'] if c.get('status')=='PASS')} "
          f"PARITY_FAIL={len(results['parity_failures'])} SKIPPED={len(results['skipped'])}")
    if results["parity_failures"]:
        print("PARITY_FAIL cells:")
        for c in results["parity_failures"]:
            print("  ", c)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
