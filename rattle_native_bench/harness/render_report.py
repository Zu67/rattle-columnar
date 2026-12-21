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
        f"warmup={cfg.get('warmup')} trials={cfg.get('trials')} seed={cfg.get('seed')}"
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
        lines.append(
            "| dataset | impl | status | p50 | p95 | mean | std | CI95 | GB/s | Mrows/s | VmHWM KiB |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|")
        for c in rows:
            st = c.get("stats") or {}
            th = c.get("throughput") or {}
            ci = "—"
            if st.get("ci95_lo_ns") is not None:
                ci = f"{_fmt_ns(st['ci95_lo_ns'])}–{_fmt_ns(st['ci95_hi_ns'])}"
            gb = th.get("gb_s")
            mr = th.get("mrows_s")
            lines.append(
                f"| {c.get('dataset')} | `{c.get('impl')}` | {c.get('status')} | "
                f"{_fmt_ns(st.get('p50_ns'))} | {_fmt_ns(st.get('p95_ns'))} | "
                f"{_fmt_ns(st.get('mean_ns'))} | {_fmt_ns(st.get('std_ns'))} | {ci} | "
                f"{'' if gb is None else f'{gb:.2f}'} | {'' if mr is None else f'{mr:.2f}'} | "
                f"{c.get('vmhwm_kb') if c.get('vmhwm_kb') is not None else '—'} |"
            )
        lines.append("")

    lines.append("## Methodology")
    lines.append("")
    lines.append("- Execution order of `(workload × dataset × implementation)` cells is shuffled with a seeded RNG to avoid thermal/cache drift bias.")
    lines.append("- Each cell: configurable warmup + trials; wall time is kernel-only for native binaries (`CLOCK_MONOTONIC` / `Instant`).")
    lines.append("- Statistics: median (p50), p95, mean, sample std, 95% bootstrap CI on the median.")
    lines.append("- Throughput uses p50 vs logical input bytes `n*24 + ceil(n/8)` and row count.")
    lines.append("- Peak RSS from `/proc/self/status` `VmHWM` (and `ru_maxrss` when the binary reports it).")
    lines.append("- `perf stat` cycles/instructions/IPC/branch-misses/LLC misses when permitted; otherwise skipped.")
    lines.append("- Bit-for-bit SHA-256 of the canonical result blob against the locked Python oracle. Mismatch → `PARITY_FAIL`.")
    lines.append("")
    return "\n".join(lines) + "\n"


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
