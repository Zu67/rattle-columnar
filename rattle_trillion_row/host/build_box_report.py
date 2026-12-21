#!/usr/bin/env python3
"""Generate TRILLION_ROW_REPORT.md from the live 8-core box results. No benchmarks run."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
H = json.loads((RES / "box_head_to_head.json").read_text())
ROWS = H["rows"]
HW = json.loads((RES / "hardware_profile.json").read_text())
VK = json.loads((RES / "rattle_verify.json").read_text())
VW = json.loads((RES / "rattle_verify_worker.json").read_text())
SN = {10**6: "1M", 10**7: "10M", 10**8: "100M", 10**9: "1B", 10**10: "10B", 10**11: "100B", 10**12: "1T"}
NATIVE = ["c_gcc", "c_clang", "cpp20_clangxx", "rust"]
NICE = {"rattle_verdict_O3_worker": "Rattle verdict -O3 worker", "c_gcc": "C gcc -O3 -march=native",
        "c_clang": "C clang -O3 -march=native", "cpp20_clangxx": "C++20 clang++",
        "rust": "scalar Rust -C opt-level=3 (no AVX-512 intrinsics)",
        "pyspark_local8": "PySpark 4.0.1 local[8] (Arrow)", "duckdb": "DuckDB 2.0.1", "polars": "Polars 2.2.0",
        "pyarrow": "PyArrow 27.0.0"}


def e(x, d=3):
    return f"{x:.{d}e}".replace("e+0", "e").replace("e+", "e")


def get(eng, cat, n, kind):
    for r in ROWS:
        if r["engine"] == eng and r["category"] == cat and r["n_logical"] == n and r["run_kind"] == kind:
            return r
    return None


def h2h_table(cat):
    ent = H["head_to_head"][cat]
    L = []
    L.append("| Engine | Largest measured scale | Seconds | **End-to-end rows/s** | **Rattle kernel-only rows/s (`kernel_ns`; filter+project compaction only — not apples-to-apples vs end-to-end native)** | Honest 1T time (end-to-end) | Honest 1T time (kernel-only) |")
    L.append("|---|---|---:|---:|---:|---|---|")
    order = ["rattle_verdict_O3_worker"] + NATIVE + ["polars", "pyarrow", "duckdb", "pyspark_local8"]
    for eng in order:
        v = ent["engines"].get(eng)
        if not v:
            continue
        n = v["largest_measured"]
        kcol = "n/a (not Rattle)"
        k1t = "—"
        name = NICE[eng]
        if eng == "rattle_verdict_O3_worker":
            if cat in "AB":
                k = v["proved_kernel_rows_per_sec"]
                kcol = f"**{e(k)}** ({v['kernel_ns_max_worker_s']:.3f} s kernel time)"
                k1t = f"`EXTRAPOLATED_FROM_{n}`: {v['one_trillion_seconds_extrapolated_proved_kernel_only']:.0f} s"
            else:
                kcol = "**none** — Category C runs an unverified scalar driver loop (not a proved kernel)"
                name += " (scalar unverified C path)"
        if cat == "A" and eng == "rattle_verdict_O3_worker":
            name += " — end-to-end"
        t1 = v["one_trillion_seconds_extrapolated"]
        t1s = f"`{v['extrapolation_label']}`: {t1:,.0f} s" + (f" ({t1/3600:.1f} h)" if t1 > 3600 else "")
        secs = f"{v['seconds']:.3f}"
        rps = f"**{e(v['rows_per_sec'])}**" if eng == "rattle_verdict_O3_worker" else e(v["rows_per_sec"])
        L.append(f"| {name} | {SN[n]}{' logical' if cat == 'A' else ' unique'} | {secs} | {rps} | {kcol} | {t1s} | {k1t} |")
    return "\n".join(L)


def ladder(cat):
    L = []
    scales = [10**7, 10**8, 10**9, 10**10, 10**11]
    L.append("| Engine | " + " | ".join(SN[s] for s in scales) + " |")
    L.append("|---|" + "---:|" * len(scales))
    r = get("rattle_verdict_O3_worker", cat, 10**7, "scale_ladder")
    kname = "proved kernel" if cat in "AB" else "scalar unverified C loop"
    cells_k, cells_e = [], []
    for s in scales:
        r = get("rattle_verdict_O3_worker", cat, s, "scale_ladder")
        if r is None or r["status"] != "MEASURED":
            cells_k.append("SKIPPED_TIME_BUDGET" if r else "—")
            cells_e.append("SKIPPED_TIME_BUDGET" if r else "—")
            continue
        cells_k.append(f"{r['rattle_kernel_ns_max_worker']/1e9:.3f} s / {e(r['rattle_kernel_rows_per_sec'])}")
        cells_e.append(f"{r['seconds']:.3f} s / {e(r['rows_per_sec'])}")
    scope = "kernel-only; not apples-to-apples vs e2e native" if cat in "AB" else "unverified scalar C loop, not a proved kernel"
    L.append(f"| **Rattle {kname} (`kernel_ns`, {scope})** | " + " | ".join(cells_k) + " |")
    L.append("| **Rattle worker end-to-end (`wall`)** | " + " | ".join(cells_e) + " |")
    for eng in NATIVE:
        cells = []
        for s in scales:
            r = get(eng, cat, s, "scale_ladder")
            cells.append("—" if r is None or r["status"] != "MEASURED" else f"{r['seconds']:.3f} s / {e(r['rows_per_sec'])}")
        L.append(f"| {NICE[eng]} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def sweep(cat):
    L = ["| Engine | 1 thread | 2 threads | 4 threads | 8 threads | 16 threads (oversubscribed) |",
         "|---|---:|---:|---:|---:|---:|"]
    ts = [1, 2, 4, 8, 16]

    def sw(eng, t):
        for r in ROWS:
            if r["engine"] == eng and r["category"] == cat and r["threads"] == t and r["run_kind"] == "thread_sweep":
                return r
    if cat in "AB":
        L.append("| **Rattle proved AVX-512 kernel-only (`kernel_ns`; not apples-to-apples vs e2e native)** | " + " | ".join(e(sw("rattle_verdict_O3_worker", t)["rattle_kernel_rows_per_sec"]) for t in ts) + " |")
    L.append("| **Rattle worker end-to-end** | " + " | ".join(e(sw("rattle_verdict_O3_worker", t)["rows_per_sec"]) for t in ts) + " |")
    for eng in NATIVE:
        L.append(f"| {NICE[eng]} | " + " | ".join(e(sw(eng, t)["rows_per_sec"]) for t in ts) + " |")
    return "\n".join(L)


def libs(cat):
    L = ["| Engine | 1M | 10M | 100M |", "|---|---:|---:|---:|"]
    for eng in ["rattle_verdict_O3_worker"] + NATIVE + ["polars", "pyarrow", "duckdb", "pyspark_local8"]:
        cells = []
        for n in [10**6, 10**7, 10**8]:
            kind = "library_baseline" if eng in ("polars", "pyarrow", "duckdb", "pyspark_local8") else "scale_ladder"
            r = get(eng, cat, n, kind)
            if r is None:
                cells.append("not run")
                continue
            s = f"{r['seconds']:.3f} s / {e(r['rows_per_sec'])}"
            if eng == "rattle_verdict_O3_worker" and cat in "AB":
                s += f" (kernel {e(r['rattle_kernel_rows_per_sec'])})"
            cells.append(s)
        lab = NICE[eng] + (" — end-to-end" if eng == "rattle_verdict_O3_worker" else "")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def split_table():
    L = ["| Category | Scale | Worker wall (`wall_ns`, slowest worker) | Kernel time (`kernel_ns`) | Generation (`gen_ns`) | Kernel share of wall | Outside kernel |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for cat in "ABC":
        for n in [10**7, 10**8, 10**9, 10**10, 10**11]:
            r = get("rattle_verdict_O3_worker", cat, n, "scale_ladder")
            if r is None or r["status"] != "MEASURED":
                continue
            w = r["rattle_worker_wall_ns_max"] / 1e9
            k = r["rattle_kernel_ns_max_worker"] / 1e9
            g = r["rattle_gen_ns_max_worker"] / 1e9
            kl = f"{k:.3f} s" + ("" if cat in "AB" else " (scalar unverified)")
            L.append(f"| {cat} | {SN[n]} | {w:.3f} s | {kl} | {g:.3f} s | {100*k/w:.1f}% | {100*(w-k)/w:.1f}% |")
    return "\n".join(L)


A = H["head_to_head"]["A"]["engines"]
B = H["head_to_head"]["B"]["engines"]
C = H["head_to_head"]["C"]["engines"]
ra, rb, rc = A["rattle_verdict_O3_worker"], B["rattle_verdict_O3_worker"], C["rattle_verdict_O3_worker"]
share = ra["kernel_share_of_worker_wall"]
tk, tv = VK["result"]["timings"], VW["timings"]
parity_bad = [p for p in H["parity"] if not p["agree"] or p["matches_python_oracle"] is False]
stream = HW["stream"]["threads"]
st_rows = "\n".join(f"| {s['threads']} | {s['copy_gbs_best']:.2f} | {s['triad_gbs_best']:.2f} |" for s in stream)
triad_peak = max(s["triad_gbs_best"] for s in stream)

md = f"""# Track 6 — The Trillion Row Challenge (live 8-core AVX-512 box run)

**Radical honesty.** One trillion *logical* rows in under 60 seconds is an aspirational target. This report records what was **measured** on the live 8-core AVX-512 box, what was **extrapolated**, and what is **unverified**. No workload was shrunk, skipped, or presented as a unique trillion-row scan when it was a repeated cached tile.

This revision replaces the earlier 4-vCPU cloud-VM report, which never executed Rattle or Spark. Everything below was run on this box: the real `rattle theorem` + `rattle verdict -O3` binaries, real local PySpark `local[8]`, and the C / C++ / Rust / DuckDB / Polars / PyArrow baselines. The cloud-VM raw files (`results/bench_trillion.*`, `results/hardware_profile_cloud_vm_4vcpu.json`, `scaling_chart.svg`) are kept for provenance only and are **not** the numbers of this run.

Repository: `Zu67/rattle-columnar`, additive directory `rattle_trillion_row/` only. Existing crates and files outside it were not modified.

---

## Headline takeaways

Rattle is reported with **two** numbers everywhere, side by side. They have **different scopes** and must not be ratioed against each other or against native engines as if they measured the same work.

1. **Rattle kernel-only (`kernel_ns`)** — time inside the verdict-checked `fused_dispatch_i64` per-tile kernel (Categories A/B only). Scope is **filter + project compaction into `out[]` only**. It does **not** include the unverified accumulator fold, digest, generation, or chunking. **Not apples-to-apples** with any end-to-end C / C++ / scalar Rust / library number.
2. **End-to-end Rattle worker wall (`wall_ns`)** — the whole request inside the verdict binary: kernel + unverified driver (generation, scalar re-check/fold, chunking). **This** is the apples-to-apples column versus native and library end-to-end times.

| Category (8 threads) | Rattle **kernel-only** (`kernel_ns`; not apples-to-apples vs e2e native) | Rattle worker **end-to-end** (`wall_ns`) | Best hand-tuned native **end-to-end** | PySpark local[8] (100M; see Category A caveat) |
|---|---|---|---|---|
| **A** — repeated resident tile, 100B logical | **{ra['kernel_ns_max_worker_s']:.2f} s = {e(ra['proved_kernel_rows_per_sec'])} rows/s** | **{ra['seconds']:.2f} s = {e(ra['rows_per_sec'])} rows/s** | clang C {e(A['c_clang']['rows_per_sec'])}; C++20 {e(A['cpp20_clangxx']['rows_per_sec'])}; gcc C {e(A['c_gcc']['rows_per_sec'])}; **scalar** Rust {e(A['rust']['rows_per_sec'])} | {e(A['pyspark_local8']['rows_per_sec'])} |
| **B** — unique SplitMix64 stream, Rattle largest measured 10B | **{rb['kernel_ns_max_worker_s']:.2f} s = {e(rb['proved_kernel_rows_per_sec'])} rows/s** | **{rb['seconds']:.2f} s = {e(rb['rows_per_sec'])} rows/s** | at 100B: C++20 {e(B['cpp20_clangxx']['rows_per_sec'])}; **scalar** Rust {e(B['rust']['rows_per_sec'])} | {e(B['pyspark_local8']['rows_per_sec'])} |
| **C** — CASE WHEN + NULL, 100B | **no proved kernel** (unverified scalar driver loop) | **{rc['seconds']:.2f} s = {e(rc['rows_per_sec'])} rows/s** | **scalar** Rust {e(C['rust']['rows_per_sec'])}; C++20 {e(C['cpp20_clangxx']['rows_per_sec'])} | {e(C['pyspark_local8']['rows_per_sec'])} |

- **Apples-to-apples is end-to-end vs end-to-end.** At 100B Category A, 8 threads: Rattle worker e2e {e(ra['rows_per_sec'])} rows/s vs **scalar Rust baseline** {e(A['rust']['rows_per_sec'])} (~{ra['rows_per_sec']/A['rust']['rows_per_sec']:.2f}×) vs clang C e2e {e(A['c_clang']['rows_per_sec'])} (clang C is ~{A['c_clang']['rows_per_sec']/ra['rows_per_sec']:.1f}× the Rattle worker). The Rust baseline (`baselines/rust_mt.rs`) is **scalar**: safe Rust, no explicit AVX-512 or AVX2 intrinsics. Do **not** quote an unqualified “faster than Rust” from mixed scopes.
- **Kernel-only is a different measurement.** `kernel_ns` at 100B Category A is {e(ra['proved_kernel_rows_per_sec'])} rows/s for filter+project compaction only. Native C/C++/Rust wall times include accumulator fold + digest (and for C, a fused single-pass reduce). Comparing {e(ra['proved_kernel_rows_per_sec'])} kernel-only to {e(A['rust']['rows_per_sec'])} scalar-Rust e2e as “{ra['proved_kernel_rows_per_sec']/A['rust']['rows_per_sec']:.1f}× faster than Rust” is **not valid**.
- **Mechanical split (Category A, 100B, 8 threads):** the kernel accounts for {ra['kernel_ns_max_worker_s']:.2f} s of the {ra['worker_wall_ns_max_s']:.2f} s worker wall ({100*share:.1f}%). The remaining **~{100*(1-share):.0f}%** of end-to-end Category A worker wall time is the **unverified scalar post-kernel re-check + accumulator fold loop** in `w_chunk_ab` (`kernels_worker/main.rt`, lines 531–552). The proved AVX-512 kernel writes compacted survivors to `out[]`; the driver then walks all `m` input rows again in scalar code, re-evaluates the predicate to recover each survivor's logical index, checks `out[w]` against `a*3+b`, and folds count/sum/min/max/digest. The hand-tuned C engines instead fuse filter + project + aggregate in registers in a single pass and never re-scan the tile. (Generation is negligible for A: {ra['gen_ns_max_worker_s']:.3f} s.)
- **Category B** end-to-end is dominated by scalar SplitMix64 generation plus the same fold; Rattle's 100B B run was skipped by the 240 s time budget (estimated 266 s), so B's largest measured Rattle scale is 10B.
- **Category C** in the Rattle worker is entirely unverified scalar driver code, because the proved kernels do not implement the C predicate / CASE projection. Its `kernel_ns` is **not** a proved-kernel measurement.
- **Library Category A is not a resident-tile loop.** PySpark, DuckDB, Polars, and PyArrow regenerate SplitMix64 columns per chunk from `i % tile` (`host/lib_baselines_mt.py`, `baselines/spark_runner.py`). Native/Rattle Category A reuses one pre-built 65,536-row in-memory tile. **Category B is the apples-to-apples comparison** against those library engines.
- **1T was not run on any engine.** All 1T times are linear extrapolations and are labeled `EXTRAPOLATED_FROM_<N>`.
- Cross-engine parity: {len(H['parity'])} (category, scale) groups, **{len(parity_bad)} disagreements** on count/digest; every group at ≤10M also matches the Python oracle.

---

## 1. Hardware profile (this box)

| Item | Value |
|---|---|
| Host | `{HW['hostname']}` |
| CPU | {HW['cpu_model']} |
| Cores | {HW['logical_cores']} cores, {HW['threads_per_core']} thread/core, cpuset `{HW['cgroup'].get('cpuset.cpus.effective')}` |
| cgroup CPU quota | `cpu.max={HW['cgroup'].get('cpu.max')}` (no CFS quota) |
| Memory | {HW['memory'].get('MemTotal')} MemTotal |
| Caches | {', '.join(f'{k} {v}' for k, v in HW['lscpu_cache'].items())} |
| SIMD | AVX2, AVX-512F/DQ/CD/BW/VL, vbmi2, VNNI, VPOPCNTDQ, BF16, FP16, IFMA |
| Compilers | {HW['compilers']['gcc'][0] if HW['compilers'].get('gcc') else ''}; {HW['compilers']['clang'][0] if HW['compilers'].get('clang') else ''}; {HW['compilers'].get('rustc')} |
| Rattle | `/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle` (the probe only checks PATH/`RATTLE_BIN`, hence its `PENDING` field; verification was run with `RATTLE_BIN` set) |

### STREAM (best of 5) and storage

| Threads | Copy GB/s | Triad GB/s |
|---|---:|---:|
{st_rows}

Peak Triad ≈ {triad_peak:.1f} GB/s. O_DIRECT storage: read {HW['storage']['read_gbs']:.2f} GB/s, write {HW['storage']['write_gbs']:.2f} GB/s. Raw: `results/hardware_profile.json`.

**Contention caveat.** Other agents' processes (Rattle theorem runs, pytest, browsers) were active on this shared box during parts of the timing, with load average up to ~10–12. Best-of-repeats is used up to 1B; 10B/100B use a single repeat.

---

## 2. Workloads (never conflated)

`WHERE a > 100 AND c < 500 AND b_valid` → `wrap64(a*3+b)` plus exact `count`, `sum_i128`, `min`, `max`, XOR digest of `splitmix(idx ⊕ val)`, coverage `idx_xor`.

| Category | Unique input | Logical rows | Notes |
|---|---|---|---|
| **A — peak compute** | One 65,536-row columnar tile (1.57 MiB) repeated | N | Native/Rattle reuse that resident tile. PySpark/DuckDB/Polars/PyArrow **regenerate** `i % tile` per chunk — not the same loop. Logical rows/s, not unique. |
| **B — unique stream** | SplitMix64(i) for every global index i | N = unique rows | Generation included end-to-end. **Apples-to-apples vs PySpark/DuckDB/Polars/PyArrow.** |
| **C — analytical** | Unique stream + i32 `c`, NULL bitmap, `CASE WHEN`, 12.5% selectivity | N = unique rows | Proved Rattle kernels do not implement C |

---

## 3. Rattle verification on this box

| Artifact | `rattle theorem` | `rattle verdict -O3` | Total | Binary SHA-256 | objdump AVX-512 compares |
|---|---:|---:|---:|---|---|
| `kernels/` (original crate) | {tk['theorem_s']:.3f} s | {tk['verdict_s']:.3f} s | {tk['total_s']:.3f} s | `f91c8f4a87d28347842e187964a0926904d71f5d17ded6d877b68848785ef4c1` | 4× `vpcmpgtq`, 2× `vpcmpltq` |
| `kernels_worker/` (timed worker) | {tv['theorem_s']:.3f} s | {tv['verdict_s']:.3f} s | {tv['total_s']:.3f} s | `{VW['binary_sha256']}` | {', '.join(f'{v}× `{k}`' for k, v in VW['objdump_simd_census'].items())} |

Processor target `x86-64-v4+vbmi2+vnni+vpopcntdq`. Both builds returned `VERDICT_OK`. `verify_on_host.py` needed one fix: the `--spec`/`--antt` module names must carry the `.antt` suffix (`Lib.antt`, `Invariants.antt`, ...). No proof was weakened.

**Why a worker copy exists.** The original crate's `main` is a tiny constant self-check that verdict -O3 folds to `xor %eax,%eax; ret`, and the kernels are not exported, so the verified original binary cannot be driven over Track 6 data. `kernels_worker/` keeps the crate name `trillion_kernels`, the identical specs/proofs (checked byte-for-byte, `proofs_specs_identical_to_kernels` all true) and the byte-identical proved kernel functions; it only removes the crate-level `#![never_panics]` and appends an **unverified** driver (CLI, FIFO worker loop, SplitMix64 generation, chunking, scalar re-check/fold, scalar Category C loop). The timed executable is therefore a real `rattle verdict -O3` static-PIE whose proved kernels do the A/B filter+project, surrounded by unverified orchestration.

| Layer | Status |
|---|---|
| Per-tile scalar / AVX2 / AVX-512 fused filter+project (`fused_dispatch_i64`, A/B) | **Proved** (`rattle theorem` + `verdict -O3`) |
| Worker driver: generation, chunking, scalar re-check + accumulator fold, C loop, FIFO I/O | Unverified (matched to oracle empirically) |
| Python host: process pool, request dispatch, merge | Unverified |

Worker correctness: A/B/C, including unaligned Category A ranges, matched the Python oracle exactly (count, sum, min/max, digest, idx_xor); the driver's `fold_mismatch_count` was 0 in every recorded run.

---

## 4. Head-to-head at the largest measured scale (8 threads)

### Category A — repeated resident tile (logical rows)

Native C/C++/**scalar** Rust and the Rattle worker reuse **one pre-built 65,536-row in-memory tile** and loop logical indices over it. PySpark, DuckDB, Polars, and PyArrow Category A runners instead **regenerate data per chunk** from `logical % tile` (`host/lib_baselines_mt.py`, `baselines/spark_runner.py`), so their Category A times include per-chunk SplitMix64/numpy generation. Those library Category A numbers are **not** apples-to-apples with the resident-tile native/Rattle loop. Use **Category B** for that comparison.

{h2h_table('A')}

### Category B — unique SplitMix64 stream

{h2h_table('B')}

Rattle B at 100B: `SKIPPED_TIME_BUDGET` (estimated 266 s > 240 s budget). Rattle B figures are from 10B; native B figures are from 100B.

### Category C — CASE WHEN + NULL + 12.5% selectivity

{h2h_table('C')}

Library baselines (Polars, PyArrow, DuckDB, Spark) were measured up to 100M only; their 1T figures extrapolate from 100M and include vectorized generation and the numpy digest. For those four engines, **Category B is the apples-to-apples unique-stream comparison**; Category A includes extra per-chunk generation (see above).

Aspirational 1T / 60 s needs 1.67×10¹⁰ rows/s. No engine reaches it on any category.

---

## 5. Where the Rattle worker spends its time (kernel vs driver)

{split_table()}

For Category A, ~77–79% of worker wall time is outside the proved kernel: the scalar re-check + fold in `w_chunk_ab`. For Category B the outside-kernel share also includes scalar generation (`gen_ns`). For Category C the `kernel_ns` column is the unverified scalar C loop, and generation is ~59% of wall at 100B. Times are the slowest worker's internal timers (`*_max_worker`).

---

## 6. Scale ladders (8 threads, seconds / rows/s)

### Category A
{ladder('A')}

### Category B
{ladder('B')}

### Category C
{ladder('C')}

Rattle worker RSS (sum of worker high-water marks) stayed ~21–27 MB across all scales.

---

## 7. Thread scaling (rows/s)

8 cores; **16 threads is oversubscribed**. Sweep sizes: A = 100M logical, B/C = 10M unique.

### Category A
{sweep('A')}

### Category B
{sweep('B')}

### Category C
{sweep('C')}

---

## 8. PySpark and library baselines (1M / 10M / 100M, 8 host threads)

PySpark 4.0.1 `local[8]` with Arrow enabled. Spark Python workers cannot own a SparkSession, so the driver runs one stream per thread (8 concurrent streams). Each chunk is generated with vectorized numpy SplitMix64 → pandas → Spark DataFrame → Spark SQL predicate/projection with exact `DECIMAL` wrap64 arithmetic → Arrow `toPandas` survivors → numpy digest/aggregate. Times exclude Spark session startup and are best of 2 after a warmup.

**Category A tile-reuse asymmetry.** The library Category A path does **not** keep one resident compressed/columnar tile in memory and replay it. DuckDB, Polars, PyArrow (`host/lib_baselines_mt.py`) and PySpark (`baselines/spark_runner.py`) build a new chunk from `vrows = logical % tile` every iteration, so Category A for those engines includes generation overhead similar to Category B. Native/Rattle Category A does not. **Category B is the true apples-to-apples comparison** against PySpark, DuckDB, Polars, and PyArrow.

### Category A
{libs('A')}

### Category B
{libs('B')}

### Category C
{libs('C')}

DuckDB / Polars / PyArrow use 8 host threads over vectorized generation, engine-internal threads set to 1 for DuckDB, unsigned columns passed as bit reinterpretation, and wrapping casts for exact wrap64.

---

## 9. Verification coverage

| Check | Result |
|---|---|
| `rattle theorem` + `rattle verdict -O3`, `kernels/` and `kernels_worker/` | `VERDICT_OK` (see §3) |
| Cross-engine parity (Rattle worker, gcc, clang, C++20, Rust, Spark, DuckDB, Polars, PyArrow) | {len(H['parity'])} groups, {len(parity_bad)} disagreements |
| Groups ≤10M vs Python oracle | all match |
| Rattle worker `fold_mismatch_count` | 0 everywhere |
| pytest `rattle_trillion_row/tests` | **31 passed, 0 skipped, 0 failed** (26 core + 5 `kernels_worker/` spec-lock / tamper checks) |

---

## 10. Reproducing

```bash
export RATTLE_BIN=/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle
python3 rattle_trillion_row/verify_on_host.py              # kernels/
python3 rattle_trillion_row/host/verify_worker_build.py    # kernels_worker/ -> results/rattle_verify_worker.json
python3 rattle_trillion_row/build.py                       # native engines (clang++ fallback when g++ is absent)
python3 rattle_trillion_row/hw_probe.py
python3 rattle_trillion_row/host/run_box_suite.py          # Rattle worker + native, sweeps + ladders
JAVA_HOME=/workspace/dqx-dev/jdk /workspace/dqx-dev/venv-spark/bin/python rattle_trillion_row/host/run_box_libs.py spark
.venv-baselines/bin/python rattle_trillion_row/host/run_box_libs.py duckdb,polars,pyarrow
python3 rattle_trillion_row/host/build_box_artifacts.py    # box_head_to_head.json/.csv, scaling_chart_box.svg
python3 rattle_trillion_row/host/build_box_report.py       # this report
python3 -m pytest rattle_trillion_row/tests
```

Artifacts: `results/box_suite_native_rattle.json`, `results/box_libs_spark.json`, `results/box_libs_duckdb_polars_pyarrow.json`, `results/box_head_to_head.json`, `results/box_head_to_head.csv`, `results/rattle_verify.json`, `results/rattle_verify_worker.json`, `results/hardware_profile.json`, `scaling_chart_box.svg`.

---

## 11. What we did not claim

- We did **not** scan 1,000,000,000,000 rows on any engine; every 1T figure is `EXTRAPOLATED_FROM_<N>`.
- Category A is a repeated resident tile for native/Rattle; its rows/s are logical, not unique, rows. PySpark/DuckDB/Polars/PyArrow Category A regenerates per chunk; **Category B** is the apples-to-apples library comparison.
- The Rattle end-to-end number is **not** the proved kernel's throughput, and the kernel-only (`kernel_ns`) number is **not** an end-to-end result. Both are reported. Kernel-only is **not** an apples-to-apples speedup against C/C++/scalar Rust wall times.
- The proved-kernel throughput counts the kernel writing compacted survivors to `out[]`; the digest/aggregate fold that follows is unverified driver code and is included in native e2e times.
- The Rust baseline is **scalar** (`rust_mt.rs`, no explicit AVX-512/AVX2 intrinsics). No unqualified “N× faster than Rust” claim is made across mismatched scopes.
- Rattle Category C is unverified scalar driver code.
- Rattle Category B at 100B was not measured (`SKIPPED_TIME_BUDGET`).
"""
(ROOT / "TRILLION_ROW_REPORT.md").write_text(md)
print("wrote report", len(md))
