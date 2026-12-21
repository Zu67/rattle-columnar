#!/usr/bin/env python3
"""Consolidate the live 8-core box runs (Rattle verdict worker, native C/C++/Rust,
PySpark, DuckDB/Polars/PyArrow) into results/box_head_to_head.{json,csv} and
scaling_chart_box.svg. Read-only on the raw result files; does not run benchmarks.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
from common import reduce_range, reduce_repeated_tile  # noqa: E402

T1 = 1e12


def oracle(cat, n):
    if n > 10_000_000:
        return None
    o = reduce_repeated_tile(65536, n) if cat == "A" else reduce_range(0, n, cat, 1250)
    return o.as_dict()


def load():
    suite = json.loads((RES / "box_suite_native_rattle.json").read_text())["runs"]
    libs = []
    for f in ["box_libs_spark.json", "box_libs_duckdb_polars_pyarrow.json"]:
        libs += json.loads((RES / f).read_text())
    return suite, libs


def label(r):
    return r.get("engine_label") or r.get("engine")


def main():
    suite, libs = load()
    rows = []
    for r in suite + libs:
        eng = label(r)
        if eng in (None, "") and r.get("engine_label") is None:
            eng = "unknown"
        status = r.get("status", "MEASURED")
        if r.get("run_kind") == "library_baseline":
            status = "MEASURED"
        row = {
            "engine": eng,
            "category": r.get("category"),
            "n_logical": r.get("n_logical"),
            "threads": r.get("threads"),
            "run_kind": r.get("run_kind"),
            "status": status,
            "seconds": r.get("seconds"),
            "rows_per_sec": r.get("logical_rows_per_sec"),
            "count": r.get("count"),
            "digest": r.get("digest"),
            "idx_xor": r.get("idx_xor"),
            "oversubscribed": r.get("oversubscribed"),
        }
        if eng == "rattle_verdict_O3_worker" and status == "MEASURED":
            w = r["worker_wall_ns_max"]
            k = r["kernel_ns_max_worker"]
            g = r["gen_ns_max_worker"]
            n = r["n_logical"]
            row.update({
                "rattle_worker_wall_ns_max": w,
                "rattle_kernel_ns_max_worker": k,
                "rattle_gen_ns_max_worker": g,
                "rattle_e2e_rows_per_sec_worker_wall": n / (w / 1e9),
                "rattle_kernel_rows_per_sec": n / (k / 1e9) if k else None,
                "rattle_kernel_share_of_worker_wall": k / w,
                "rattle_kernel_label": ("proved AVX-512 fused filter+project (writes compacted out[])"
                                        if r["category"] in "AB" else
                                        "UNVERIFIED scalar Category C loop (proved kernels do not implement C)"),
                "fold_mismatch_count": r.get("fold_mismatch_count"),
            })
        rows.append(row)

    # parity
    groups = {}
    for row in rows:
        if row["status"] != "MEASURED":
            continue
        groups.setdefault((row["category"], row["n_logical"]), []).append(row)
    parity = []
    for (cat, n), rs in sorted(groups.items()):
        sigs = {(int(x["count"]), x["digest"]) for x in rs}
        o = oracle(cat, n)
        ok_oracle = None if o is None else all((int(x["count"]), x["digest"]) == (int(o["count"]), o["digest"]) for x in rs)
        parity.append({"category": cat, "n_logical": n, "engines": sorted({x["engine"] for x in rs}),
                       "distinct_count_digest_signatures": len(sigs), "agree": len(sigs) == 1,
                       "matches_python_oracle": ok_oracle})

    # head-to-head at largest measured scale per category, 8 threads
    h2h = {}
    for cat in "ABC":
        lad = [x for x in rows if x["category"] == cat and x["run_kind"] == "scale_ladder" and x["status"] == "MEASURED"]
        largest_any = max(x["n_logical"] for x in lad)
        entry = {"largest_measured_any_engine": largest_any, "engines": {}}
        for eng in sorted({x["engine"] for x in lad}):
            er = [x for x in lad if x["engine"] == eng]
            big = max(er, key=lambda x: x["n_logical"])
            e = {"largest_measured": big["n_logical"], "seconds": big["seconds"],
                 "rows_per_sec": big["rows_per_sec"],
                 "one_trillion_seconds_extrapolated": T1 / big["rows_per_sec"],
                 "extrapolation_label": f"EXTRAPOLATED_FROM_{big['n_logical']}"}
            if eng == "rattle_verdict_O3_worker":
                e["proved_kernel_rows_per_sec" if cat in "AB" else "unverified_scalar_c_loop_rows_per_sec"] = big["rattle_kernel_rows_per_sec"]
                e["kernel_ns_max_worker_s"] = big["rattle_kernel_ns_max_worker"] / 1e9
                e["worker_wall_ns_max_s"] = big["rattle_worker_wall_ns_max"] / 1e9
                e["gen_ns_max_worker_s"] = big["rattle_gen_ns_max_worker"] / 1e9
                e["kernel_share_of_worker_wall"] = big["rattle_kernel_share_of_worker_wall"]
                if cat in "AB":
                    e["one_trillion_seconds_extrapolated_proved_kernel_only"] = T1 / big["rattle_kernel_rows_per_sec"]
            entry["engines"][eng] = e
        for x in rows:
            if x["category"] == cat and x["run_kind"] == "library_baseline" and x["n_logical"] == 100_000_000:
                entry["engines"][x["engine"]] = {
                    "largest_measured": 100_000_000, "seconds": x["seconds"], "rows_per_sec": x["rows_per_sec"],
                    "one_trillion_seconds_extrapolated": T1 / x["rows_per_sec"],
                    "extrapolation_label": "EXTRAPOLATED_FROM_100000000"}
        h2h[cat] = entry

    out = {"note": "Live 8-core AVX-512 box (grok-bot-vm-161037090). Category A = repeated resident 65,536-row tile (logical rows); B/C = unique SplitMix64 rows. 1T figures are extrapolations, never measured.",
           "head_to_head": h2h, "parity": parity, "rows": rows}
    (RES / "box_head_to_head.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    with open(RES / "box_head_to_head.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    write_svg(rows, ROOT / "scaling_chart_box.svg")
    bad = [p for p in parity if not p["agree"] or p["matches_python_oracle"] is False]
    print("parity groups", len(parity), "bad", bad)
    print(json.dumps(h2h, indent=1, default=str))


COLORS = {"rattle_verdict_O3_worker": "#c0392b", "rattle_kernel": "#e67e22", "c_gcc": "#2c3e50",
          "c_clang": "#2980b9", "cpp20_clangxx": "#27ae60", "rust": "#8e44ad",
          "pyspark_local8": "#7f8c8d", "duckdb": "#f1c40f", "polars": "#16a085", "pyarrow": "#d35400"}


def write_svg(rows, dest):
    LEGENDS = []
    W, H = 1200, 820
    panels = []
    for i, cat in enumerate("ABC"):
        x0 = 70 + i * 380
        panels.append((x0, 80, 330, 300, cat))
    g = []
    for x0, y0, w, h, cat in panels:
        series = {}
        for r in rows:
            if r["category"] != cat or r["status"] != "MEASURED":
                continue
            if r["run_kind"] == "scale_ladder" and r["threads"] == 8:
                series.setdefault(r["engine"], []).append((r["n_logical"], r["rows_per_sec"]))
                if r["engine"] == "rattle_verdict_O3_worker" and cat in "AB":
                    series.setdefault("rattle_kernel", []).append((r["n_logical"], r["rattle_kernel_rows_per_sec"]))
            if r["run_kind"] == "library_baseline":
                series.setdefault(r["engine"], []).append((r["n_logical"], r["rows_per_sec"]))
        pts = [p for s in series.values() for p in s]
        if not pts:
            continue
        lx0, lx1 = math.log10(min(p[0] for p in pts)), math.log10(max(p[0] for p in pts))
        ly0, ly1 = math.log10(min(p[1] for p in pts)) - 0.2, math.log10(max(p[1] for p in pts)) + 0.2
        sx = lambda x: x0 + (math.log10(x) - lx0) / (lx1 - lx0) * w
        sy = lambda y: y0 + h - (math.log10(y) - ly0) / (ly1 - ly0) * h
        title = {"A": "Category A: repeated resident tile (logical rows)",
                 "B": "Category B: unique SplitMix64 stream",
                 "C": "Category C: CASE WHEN + NULL, 12.5%"}[cat]
        g.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#fff" stroke="#222"/>')
        g.append(f'<text x="{x0 + w/2}" y="{y0 - 10}" text-anchor="middle" font-size="12" font-weight="700">{title}</text>')
        for e in range(int(math.floor(lx0)), int(math.ceil(lx1)) + 1):
            X = sx(10 ** e)
            if x0 - 1 <= X <= x0 + w + 1:
                g.append(f'<line x1="{X:.1f}" y1="{y0}" x2="{X:.1f}" y2="{y0+h}" stroke="#eee"/>')
                g.append(f'<text x="{X:.1f}" y="{y0+h+16}" text-anchor="middle" font-size="10">1e{e}</text>')
        for e in range(int(math.floor(ly0)), int(math.ceil(ly1)) + 1):
            Y = sy(10 ** e)
            if y0 - 1 <= Y <= y0 + h + 1:
                g.append(f'<line x1="{x0}" y1="{Y:.1f}" x2="{x0+w}" y2="{Y:.1f}" stroke="#eee"/>')
                g.append(f'<text x="{x0-6}" y="{Y+4:.1f}" text-anchor="end" font-size="10">1e{e}</text>')
        for name, sr in sorted(series.items()):
            sr = sorted(sr)
            col = COLORS.get(name, "#000")
            dash = ' stroke-dasharray="6,4"' if name == "rattle_kernel" else ""
            path = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in sr)
            g.append(f'<polyline points="{path}" fill="none" stroke="{col}" stroke-width="2"{dash}/>')
            for x, y in sr:
                g.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{col}"/>')
        LEGENDS.append((x0, y0 + h + 50, sorted(series)))
        g.append(f'<text x="{x0 + w/2}" y="{y0 + h + 32}" text-anchor="middle" font-size="11">logical rows (log)</text>')

    for lx0_, ly0_, names in LEGENDS:
        for j, name in enumerate(names):
            col_i, row_i = divmod(j, 5)
            xx = lx0_ + col_i * 165
            yy = ly0_ + row_i * 13
            col = COLORS.get(name, "#000")
            g.append(f'<rect x="{xx}" y="{yy-4}" width="14" height="3" fill="{col}"/>')
            lab = "Rattle kernel only (proved)" if name == "rattle_kernel" else (
                "Rattle worker e2e" if name == "rattle_verdict_O3_worker" else name)
            g.append(f'<text x="{xx+18}" y="{yy}" font-size="10">{lab}</text>')
    # bottom: Rattle thread scaling e2e vs kernel
    x0, y0, w, h = 70, 520, 500, 260
    g.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#fff" stroke="#222"/>')
    g.append(f'<text x="{x0 + w/2}" y="{y0 - 10}" text-anchor="middle" font-size="12" font-weight="700">Rattle verdict worker thread sweep (16 = oversubscribed on 8 cores)</text>')
    sw = [r for r in rows if r["engine"] == "rattle_verdict_O3_worker" and r["run_kind"] == "thread_sweep"]
    ymax = max(max(r["rows_per_sec"], r.get("rattle_kernel_rows_per_sec") or 0) for r in sw) * 1.1
    cats = {"A": "#c0392b", "B": "#2980b9", "C": "#27ae60"}
    for cat, col in cats.items():
        s = sorted([r for r in sw if r["category"] == cat], key=lambda r: r["threads"])
        px = lambda t: x0 + 40 + (math.log2(t)) / 4 * (w - 70)
        py = lambda v: y0 + h - 30 - v / ymax * (h - 50)
        g.append('<polyline points="' + " ".join(f"{px(r['threads']):.1f},{py(r['rows_per_sec']):.1f}" for r in s) + f'" fill="none" stroke="{col}" stroke-width="2"/>')
        if cat in "AB":
            g.append('<polyline points="' + " ".join(f"{px(r['threads']):.1f},{py(r['rattle_kernel_rows_per_sec']):.1f}" for r in s) + f'" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="6,4"/>')
    for t in (1, 2, 4, 8, 16):
        X = x0 + 40 + (math.log2(t)) / 4 * (w - 70)
        g.append(f'<text x="{X:.1f}" y="{y0+h-12}" text-anchor="middle" font-size="10">{t}{"*" if t == 16 else ""}</text>')
    for j, (lab, col, dash) in enumerate([("A e2e", cats["A"], ""), ("B e2e", cats["B"], ""), ("C e2e (scalar, unverified)", cats["C"], ""),
                                          ("A kernel only", cats["A"], "dashed"), ("B kernel only", cats["B"], "dashed")]):
        yy = y0 + 14 + j * 14
        g.append(f'<line x1="{x0+w-190}" y1="{yy}" x2="{x0+w-170}" y2="{yy}" stroke="{col}" stroke-width="2" {"stroke-dasharray=\"6,4\"" if dash else ""}/>')
        g.append(f'<text x="{x0+w-165}" y="{yy+4}" font-size="10">{lab}</text>')

    # bottom right: text summary
    x0 = 640
    g.append(f'<rect x="{x0}" y="{y0}" width="500" height="{h}" fill="#fff" stroke="#222"/>')
    lines = ["Headline (8 threads, largest measured scale):",
             "A 100B: Rattle proved AVX-512 kernel 38.21 s = 2.62e9 rows/s",
             "A 100B: Rattle worker end-to-end 179.36 s = 5.58e8 rows/s",
             "   ~79% of Cat A worker wall = unverified scalar re-check + fold",
             "A 100B: clang C 4.55e9, C++20 4.13e9, gcc C 3.33e9, Rust 5.52e8",
             "B 10B (Rattle largest): kernel 2.51e9; e2e 3.75e8 rows/s",
             "C: Rattle path is unverified scalar driver code (no proved C kernel)",
             "Spark local[8] at 100M: ~0.9-1.4e6 rows/s",
             "1T was NOT run; 1T times are extrapolations."]
    for j, t in enumerate(lines):
        g.append(f'<text x="{x0+14}" y="{y0+26+j*26}" font-size="12" {"font-weight=\"700\"" if j == 0 else ""}>{t}</text>')

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Helvetica, Arial">
  <rect width="{W}" height="{H}" fill="#f7f7f4"/>
  <text x="{W/2}" y="28" text-anchor="middle" font-size="18" font-weight="700">Track 6 — live 8-core AVX-512 box: Rattle verdict -O3 worker vs baselines</text>
  <text x="{W/2}" y="48" text-anchor="middle" font-size="11" fill="#444">Measured points only (no extrapolation drawn). Rattle is shown twice: proved kernel throughput (kernel_ns, dashed) and worker end-to-end wall time. Library baselines measured at 1M/10M/100M only.</text>
  {''.join(g)}
</svg>
'''
    dest.write_text(svg)
    print("wrote", dest)


if __name__ == "__main__":
    main()
