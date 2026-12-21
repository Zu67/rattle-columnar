"""Render a Markdown report from track1_results.json."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _fmt_ns(ns) -> str:
    if ns is None:
        return "—"
    if ns < 1e3:
        return f"{ns:.0f} ns"
    if ns < 1e6:
        return f"{ns/1e3:.2f} µs"
    if ns < 1e9:
        return f"{ns/1e6:.3f} ms"
    return f"{ns/1e9:.3f} s"


def render_markdown(results: dict) -> str:
    lines = []
    lines.append("# Track 1 — Beat Optimized Native Languages")
    lines.append("")
    lines.append(f"Oracle: `{results.get('oracle_version')}`")
    lines.append(f"Created: {results.get('created_utc')}")
    cfg = results.get("config") or {}
    lines.append(
        f"Config: n={cfg.get('n')} page_rows={cfg.get('page_rows')} "
        f"warmup={cfg.get('warmup')} trials={cfg.get('trials')} seed={cfg.get('seed')} "
        f"timing_scope=`{cfg.get('timing_scope') or 'kernel_only'}`"
    )
    lines.append("")
    host = results.get("host") or {}
    lines.append("## Host")
    lines.append("")
    lines.append(f"- platform: {host.get('platform')}")
    lines.append(f"- python: {host.get('python')}")
    eng = results.get("engines") or {}
    if eng:
        lines.append("- engines: " + ", ".join(f"{k} {v}" for k, v in eng.items()))
    perf = results.get("perf") or {}
    lines.append(f"- perf: {perf.get('detail')}")
    threads = cfg.get("threads") or {}
    if threads:
        lines.append("- threads pinned: " + ", ".join(f"{k}={v}" for k, v in threads.items()))
    lines.append("")

    proof = results.get("proof") or {}
    lines.append("## Proof level (Rattle)")
    lines.append("")
    lines.append(
        f"- **{proof.get('proof_level') or 'level-3-memory-safety-and-termination'}**: "
        "memory-safety and termination. **Not** functional equivalence to the oracle."
    )
    if proof.get("proof_level_note"):
        lines.append(f"- {proof['proof_level_note']}")
    simd_scope = proof.get("simd_scope") or {}
    if simd_scope:
        lines.append("")
        lines.append("Rattle SIMD crate — which workloads actually execute SIMD instructions:")
        lines.append("")
        lines.append("| workload | simd_scope |")
        lines.append("|---|---|")
        for wl, scope in simd_scope.items():
            lines.append(f"| `{wl}` | `{scope}` |")
    lines.append("")

    builds = results.get("builds") or {}
    if builds:
        lines.append("## Builds")
        lines.append("")
        lines.append("| artifact | ok | notes |")
        lines.append("|---|---|---|")
        for name, rec in builds.items():
            if not isinstance(rec, dict):
                continue
            lines.append(f"| `{name}` | {rec.get('ok')} | {(rec.get('log') or rec.get('path') or '')} |")
        lines.append("")

    cells = results.get("cells") or []
    n_pass = sum(1 for c in cells if c.get("status") == "PASS")
    n_fail = sum(1 for c in cells if c.get("status") == "PARITY_FAIL")
    n_skip = sum(1 for c in cells if c.get("status") == "SKIPPED")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- cells: **{len(cells)}**  PASS **{n_pass}**  PARITY_FAIL **{n_fail}**  SKIPPED **{n_skip}**")
    lines.append(f"- randomized order is a permutation: `{results.get('order_is_permutation')}`")
    lines.append("- every timed cell records `timing_scope=kernel_only` (setup / encode / process-spawn outside the timer)")
    if results.get("parity_failures"):
        lines.append("")
        lines.append("### PARITY_FAIL")
        lines.append("")
        for c in results["parity_failures"]:
            lines.append(f"- `{c}`")
    lines.append("")

    by_wl: dict[str, list] = defaultdict(list)
    for c in cells:
        by_wl[c.get("workload", "?")].append(c)

    for wl, rows in by_wl.items():
        lines.append(f"## {wl}")
        lines.append("")
        if wl == "W6_compressed":
            lines.append(
                "W6 rows are grouped by **decompressor** (`libdeflate`, `zlib-ng`, `zlib`, "
                "`rattle_zip`). Compare C/C++/Rust/Python on stock `zlib`; compare fast "
                "paths only within the same decompressor."
            )
            lines.append("")
            by_dec: dict[str, list] = defaultdict(list)
            for c in rows:
                by_dec[c.get("decompressor") or "none"].append(c)
            for dec, drows in sorted(by_dec.items()):
                lines.append(f"### decompressor `{dec}`")
                lines.append("")
                _emit_table(lines, drows)
        else:
            _emit_table(lines, rows)

    lines.append("## Methodology")
    lines.append("")
    lines.append("- Execution order of `(workload × dataset × implementation × decompressor)` cells is shuffled with a seeded RNG to avoid thermal/cache drift bias.")
    lines.append("- **timing_scope=`kernel_only`**: C/C++/Rust pre-allocate output + scratch outside the loop; engines construct Arrow/Polars/DuckDB inputs (and `duckdb.connect()`) once before warmup; Rattle loads the dataset once and runs a persistent GO/ACK kernel loop (no spawn, no full data pipe per trial). Result byte-packing / hashing is after the timer.")
    lines.append("- W6 never uses opaque `auto`: every row records an explicit `decompressor` (`libdeflate` / `zlib-ng` / `zlib` / `rattle_zip`).")
    lines.append("- W5 engine rows that cannot unpack 10-bit natively are `SKIPPED` (`no_native_10bit_unpack`) — they never silently alias NumPy.")
    lines.append("- Rattle rows are always emitted. Unverified or absent binaries are `SKIPPED` (never dropped). A proved row records `proved: true` and `binary_sha256` matching `proof_manifest.json`.")
    lines.append("- Rattle proofs are **Level-3 memory-safety & termination**, not functional equivalence to the oracle.")
    lines.append("- Statistics: median (p50), p95, mean, sample std, 95% bootstrap CI on the median.")
    lines.append("- Throughput uses p50 vs logical input bytes `n*24 + ceil(n/8)` and row count.")
    lines.append("- Peak RSS from `/proc/self/status` `VmHWM` (and `ru_maxrss` when the binary reports it).")
    lines.append("- `perf stat` cycles/instructions/IPC/branch-misses/LLC misses when permitted; otherwise skipped.")
    lines.append("- Bit-for-bit SHA-256 of the canonical result blob against the locked Python oracle. Mismatch → `PARITY_FAIL`.")
    lines.append("- Engines pinned to one thread (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `POLARS_MAX_THREADS=1`, `ARROW_NUM_THREADS=1`, DuckDB `threads=1`).")
    lines.append("")
    return "\n".join(lines) + "\n"


def _emit_table(lines: list[str], rows: list) -> None:
    lines.append(
        "| dataset | impl | status | timing_scope | decompressor | proved | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |"
    )
    lines.append("|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for c in rows:
        st = c.get("stats") or {}
        th = c.get("throughput") or {}
        ci = "—"
        if st.get("ci95_lo_ns") is not None:
            ci = f"{_fmt_ns(st['ci95_lo_ns'])}–{_fmt_ns(st['ci95_hi_ns'])}"
        gb = th.get("gb_s")
        mr = th.get("mrows_s")
        proved = c.get("proved")
        proved_s = "" if proved is None else str(proved)
        lines.append(
            f"| {c.get('dataset')} | `{c.get('impl')}` | {c.get('status')} | "
            f"`{c.get('timing_scope') or 'kernel_only'}` | `{c.get('decompressor') or 'none'}` | {proved_s} | "
            f"{_fmt_ns(st.get('p50_ns'))} | {_fmt_ns(st.get('p95_ns'))} | "
            f"{_fmt_ns(st.get('mean_ns'))} | {_fmt_ns(st.get('std_ns'))} | {ci} | "
            f"{'' if gb is None else f'{gb:.2f}'} | {'' if mr is None else f'{mr:.2f}'} | "
            f"{c.get('vmhwm_kb') if c.get('vmhwm_kb') is not None else '—'} |"
        )
    lines.append("")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    args = ap.parse_args()
    results = json.loads(args.json_path.read_text())
    md = render_markdown(results)
    out = args.output or args.json_path.with_suffix(".md")
    out.write_text(md)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
