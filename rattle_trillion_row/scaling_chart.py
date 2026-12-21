#!/usr/bin/env python3
"""Publication-grade SVG chart from bench_trillion.json. Zero required plotting deps."""
from __future__ import annotations

import json
from pathlib import Path


def _num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def write_svg(payload: dict, dest: Path) -> None:
    runs = payload.get("runs", [])
    W, H = 1200, 820
    pad_l, pad_r, pad_t, pad_b = 80, 40, 56, 70

    def panel(x0, y0, w, h, title, series, xlabel, ylabel, logx=False, logy=False):
        """series: list of {label, xs, ys, color}"""
        parts = []
        parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#fff" stroke="#222" stroke-width="1"/>')
        parts.append(f'<text x="{x0 + w/2}" y="{y0 - 10}" text-anchor="middle" font-family="DejaVu Sans, Helvetica, Arial" font-size="14" font-weight="700">{title}</text>')
        xs_all, ys_all = [], []
        for s in series:
            xs_all.extend(s["xs"])
            ys_all.extend(s["ys"])
        if not xs_all or not ys_all:
            parts.append(f'<text x="{x0+w/2}" y="{y0+h/2}" text-anchor="middle" fill="#888">no data</text>')
            return parts
        xmin, xmax = min(xs_all), max(xs_all)
        ymin, ymax = min(ys_all), max(ys_all)
        if xmin == xmax:
            xmax = xmin + 1
        if ymin == ymax:
            ymax = ymin + 1

        def sx(x):
            if logx:
                import math
                x = math.log10(max(x, 1e-12))
                a, b = math.log10(max(xmin, 1e-12)), math.log10(max(xmax, 1e-12))
                return x0 + 8 + (w - 16) * (x - a) / (b - a if b != a else 1)
            return x0 + 8 + (w - 16) * (x - xmin) / (xmax - xmin)

        def sy(y):
            if logy:
                import math
                y = math.log10(max(y, 1e-12))
                a, b = math.log10(max(ymin, 1e-12)), math.log10(max(ymax, 1e-12))
                return y0 + h - 8 - (h - 16) * (y - a) / (b - a if b != a else 1)
            return y0 + h - 8 - (h - 16) * (y - ymin) / (ymax - ymin)

        for s in series:
            pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(s["xs"], s["ys"]))
            parts.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2" points="{pts}"/>')
            for x, y in zip(s["xs"], s["ys"]):
                parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.2" fill="{s["color"]}"/>')
        parts.append(f'<text x="{x0 + w/2}" y="{y0 + h + 28}" text-anchor="middle" font-size="11" font-family="DejaVu Sans, Helvetica, Arial">{xlabel}</text>')
        parts.append(f'<text x="{x0 - 8}" y="{y0 + h/2}" text-anchor="middle" font-size="11" font-family="DejaVu Sans, Helvetica, Arial" transform="rotate(-90 {x0-8} {y0+h/2})">{ylabel}</text>')
        # legend
        lx, ly = x0 + 12, y0 + 16
        for s in series:
            parts.append(f'<rect x="{lx}" y="{ly-8}" width="12" height="4" fill="{s["color"]}"/>')
            parts.append(f'<text x="{lx+16}" y="{ly-4}" font-size="10" font-family="DejaVu Sans, Helvetica, Arial">{s["label"]}</text>')
            ly += 14
        return parts

    colors = {"A": "#1f4e79", "B": "#c45911", "C": "#548235", "A_ex": "#9dc3e6", "B_ex": "#f4b183", "C_ex": "#a9d18e"}
    scale_series = []
    for cat in ("A", "B", "C"):
        xs, ys, xs_e, ys_e = [], [], [], []
        for r in runs:
            if r.get("category") != cat:
                continue
            if r.get("run_kind") == "scale_ladder" and r.get("measured"):
                xs.append(_num(r.get("n_logical"), 0))
                ys.append(_num(r.get("logical_rows_per_sec"), 0))
            if str(r.get("status", "")).startswith("EXTRAPOLATED") and _num(r.get("source_rps")):
                xs_e.append(_num(r.get("n_logical"), 0))
                ys_e.append(_num(r.get("source_rps"), 0))
        if xs:
            scale_series.append({"label": f"Cat {cat} measured", "xs": xs, "ys": ys, "color": colors[cat]})
        if xs_e:
            scale_series.append({"label": f"Cat {cat} extrapolated rps (not a 1T measurement)", "xs": xs_e, "ys": ys_e, "color": colors[cat + "_ex"]})

    time_series = []
    for cat in ("A", "B", "C"):
        xs, ys = [], []
        for r in runs:
            if r.get("category") == cat and r.get("run_kind") == "scale_ladder" and r.get("measured"):
                xs.append(_num(r.get("n_logical"), 0))
                ys.append(_num(r.get("seconds"), 0))
        if xs:
            time_series.append({"label": f"Cat {cat}", "xs": xs, "ys": ys, "color": colors[cat]})

    thr_series = []
    for cat in ("A", "B", "C"):
        xs, ys = [], []
        for r in runs:
            if r.get("category") == cat and r.get("run_kind") == "thread_sweep" and _num(r.get("logical_rows_per_sec")):
                xs.append(_num(r.get("threads"), 0))
                ys.append(_num(r.get("logical_rows_per_sec"), 0))
        if xs:
            thr_series.append({"label": f"Cat {cat}", "xs": xs, "ys": ys, "color": colors[cat]})

    base_series = []
    cmap = {"c_gcc": "#1f4e79", "c_clang": "#2e75b6", "cpp20_gxx": "#833c0c", "rustc": "#c00000",
            "pyarrow": "#7030a0", "polars": "#00b050", "duckdb": "#ffc000", "pyspark": "#636363"}
    by = {}
    for r in runs:
        if r.get("run_kind") not in ("baseline_10M", "baseline_1M_python"):
            continue
        name = r.get("baseline_name") or r.get("engine")
        cat = r.get("category") or "B"
        rps = _num(r.get("logical_rows_per_sec"))
        if not name or rps is None:
            continue
        by.setdefault(name, {"xs": [], "ys": []})
        xmap = {"A": 1, "B": 2, "C": 3}
        by[name]["xs"].append(xmap.get(cat, 2))
        by[name]["ys"].append(rps)
    for name, s in by.items():
        base_series.append({"label": name, "xs": s["xs"], "ys": s["ys"], "color": cmap.get(name, "#333")})

    pw, ph = 540, 300
    g = []
    g += panel(pad_l, pad_t + 10, pw, ph, "Logical rows/sec vs scale (measured)", scale_series, "logical rows (log)", "rows/sec (log)", logx=True, logy=True)
    g += panel(pad_l + pw + 40, pad_t + 10, pw, ph, "Elapsed seconds vs scale (measured only)", time_series, "logical rows (log)", "seconds (log)", logx=True, logy=True)
    g += panel(pad_l, pad_t + ph + 80, pw, ph, "Thread scaling (1,2,4,8,16) — 8/16 oversubscribed on 4 vCPU", thr_series, "threads", "rows/sec")
    g += panel(pad_l + pw + 40, pad_t + ph + 80, pw, ph, "Baselines at 10M (native) / 1M (Python libs)", base_series, "category A=1 B=2 C=3", "rows/sec (log)", logy=True)

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" fill="#f7f7f4"/>
  <text x="{W/2}" y="28" text-anchor="middle" font-family="DejaVu Sans, Helvetica, Arial" font-size="18" font-weight="700">Track 6 — Trillion Row Challenge (honest scaling)</text>
  <text x="{W/2}" y="46" text-anchor="middle" font-family="DejaVu Sans, Helvetica, Arial" font-size="11" fill="#444">Category A = repeated resident tile (report unique vs logical). B = unique SplitMix64 stream. C = CASE WHEN + NULL + selectivity. Hollow/pale = EXTRAPOLATED, never a measured 1T.</text>
  {''.join(g)}
</svg>
'''
    dest.write_text(svg)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    payload = json.loads((root / "results" / "bench_trillion.json").read_text())
    write_svg(payload, root / "scaling_chart.svg")
    print("wrote", root / "scaling_chart.svg")
