# Track 6 — The Trillion Row Challenge

**Radical honesty.** One trillion *logical* rows in under 60 seconds is an aspirational target. This report records what was **measured** on this VM, what was **extrapolated**, and what is **unverified**. No workload was shrunk, skipped, or presented as a unique trillion-row scan when it was a repeated cached tile.

Repository: `Zu67/rattle-columnar`, additive directory `rattle_trillion_row/` only. Existing crates were not modified.

---

## 1. Hardware profile

| Item | Value |
|---|---|
| CPU | Intel(R) Xeon(R) Processor, KVM, 2400 MHz |
| Physical cores | 4 (1 socket, 1 thread/core) |
| Logical / online vCPUs | 4 / 4 (`cpuset` 0–3) |
| cgroup CPU quota | cgroup v2 `cpu.max=max` (no CFS quota). Real cap = 4 cpuset vCPUs |
| Memory | 16 373 308 kB MemTotal (~15.6 GiB); cgroup `memory.max` ≈ 14.6 GiB |
| L1d / L1i | 48 KiB × 4 / 32 KiB × 4 |
| L2 | 2 MiB × 4 (8 MiB total) |
| L3 | 320 MiB shared |
| NUMA | 1 node (node0, CPUs 0–3). `numactl` not installed |
| SIMD | AVX2, AVX-512F/DQ/CD/BW/VL, `avx512_vbmi2`, VNNI, VBMI, VPOPCNTDQ, BF16, FP16, IFMA (see `results/hardware_profile.json` flags) |
| Compilers | GCC 13.3.0, Clang 18.1.3, rustc 1.83.0 |
| Rattle binary | **not installed** (`which rattle` empty, `RATTLE_BIN` unset) → `PENDING_HOST_RATTLE_VERDICT` |

### Measured STREAM (multithreaded C, best of 5)

Arrays: 40×10⁶ doubles × 3 ≈ 960 MiB (above 320 MiB L3). Figures below are the committed `hardware_profile.json` (re-run during `demo.py`). An earlier quiet-machine run saw 4-thread Triad **52.08 GB/s**; STREAM on this VM is noisy under load. We publish the committed file, not the higher number.

| Threads | Copy GB/s | Triad GB/s |
|---|---:|---:|
| 1 | 11.49 | 12.50 |
| 2 | 21.33 | 23.04 |
| 3 | 28.03 | 33.37 |
| 4 | 31.29 | **36.17** |

Bandwidth scales ~2.9× from 1→4 threads. Peak DRAM-ish ceiling ≈ **36 GB/s** (Triad; up to ~52 GB/s observed). Unique 24-byte rows at 36 GB/s would be ~1.5×10⁹ rows/s — an upper bound for Category B/C, **not** achieved (generation + digest sit below it).

### Measured storage (O_DIRECT, 256 MiB, 1 MiB blocks)

| | GB/s |
|---|---:|
| Sequential write | 1.13 |
| Sequential read | 2.02 |

Storage is far below DRAM. Track 6 did **not** use disk as the unique-row source; Categories B/C generate in memory. A storage-backed trillion-row scan at 2.2 GB/s would take ~3 hours for 24 TB of uncompressed columns — stated so it is not confused with the in-memory numbers below.

Raw: `results/hardware_profile.json`.

---

## 2. Workloads (never conflated)

Canonical spec: `common.py`. Query A/B matches the existing verified Rattle `fused_expected`:

`WHERE a > 100 AND c < 500 AND b_valid` → `wrap64(a*3+b)` plus exact `count`, `sum_i128`, `min`, `max`, XOR digest of `splitmix(idx ⊕ val)`, and coverage `idx_xor = XOR[start, end)`.

| Category | Unique input | Logical rows | What the timer includes |
|---|---|---|---|
| **A — peak compute** | One 65 536-row columnar tile (1.57 MiB): 3×i64 + validity. Repeated. | N (10M…100B measured) | Kernel only (no generation in the timed loop after fill) |
| **B — unique stream** | SplitMix64(i) for every global index i. **No repeated buffer.** | N = unique rows | End-to-end (gen+kernel). Kernel-only reported separately |
| **C — analytical** | Same unique stream + i32 `c`, NULL bitmap (~12.5% nulls), `CASE WHEN`, selectivity 1% / 12.5% / 50% | N = unique rows | End-to-end (gen+kernel) |

Category A unique volume is **constant** (tile). Reporting only “rows/s” without unique bytes would be the lie this track forbids.

`b_valid` = `(lane3 & 7) != 0` (LSB-first Arrow bitmap). Digest uses the **logical** index so even-repeat Category A cannot XOR to 0.

---

## 3. Verified kernel vs unverified orchestration

| Layer | Status on this VM | Status on a host with `rattle` |
|---|---|---|
| Per-tile scalar / AVX2 / AVX-512 predicate + fused filter+project (`kernels/main.rt`, `IsPredTile`, `fused_expected`) | Sources + AnTT proofs + SHA-256 spec lock committed. **No theorem/verdict run** | `python3 rattle_trillion_row/verify_on_host.py` → `rattle theorem` + `rattle verdict -O3 --processor x86-64-v4+vbmi2+vnni+vpopcntdq` |
| Multithreaded driver (pthreads, affinity, partitions, reduction merge, generation, C fused-reduce without materializing) | **Unverified.** Empirically matched to the Python oracle | Still unverified by construction |

We do **not** fake a Rattle verdict. `results/rattle_verify.json` records `PENDING_HOST_RATTLE_VERDICT`.

C AVX-512 inner loop implements the same predicate (`vpcmpgtq`/`vpcmpltq` + validity byte) and wrapping `3*a+b`, then reduces without writing a selection vector. That reduce path is **not** the verdict-checked `asm fn`; it is checked against `common.py`.

---

## 4. Measured results (gcc `-O3 -march=native`, 4 threads unless noted)

### Category A — resident columnar tile (unique = 65 536 rows / 1.57 MiB)

| Scale | Logical rows | Unique rows | Seconds | Logical rows/s | Unique GB/s | Peak RSS | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| 10M | 1e7 | 65536 | 0.0060 | 1.66×10⁹ | — | 3.6 MiB | **MEASURED** |
| 100M | 1e8 | 65536 | 0.0398 | 2.52×10⁹ | — | 3.6 MiB | **MEASURED** |
| 1B | 1e9 | 65536 | 0.414 | 2.42×10⁹ | — | 3.6 MiB | **MEASURED** |
| 10B | 1e10 | 65536 | 3.97 | 2.52×10⁹ | — | 3.6 MiB | **MEASURED** |
| 100B | 1e11 | 65536 | **40.03** | **2.50×10⁹** | tile is L2-resident | 3.6 MiB | **MEASURED** |
| 1T | 1e12 | 65536 | **400.3 (est.)** | 2.50×10⁹ | | | **`EXTRAPOLATED_FROM_100B` — not measured** |

Aspirational 1T / 60 s needs 1.67×10¹⁰ logical rows/s. Measured peak is 2.50×10⁹ (**6.7× short**). RSS does not grow with N.

### Category B — unique SplitMix64 stream (unique = logical)

| Scale | Unique rows | Unique bytes | Seconds | Unique rows/s | E2E GB/s | Kernel-only (avg thread) | Gen (avg thread) | RSS | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10M | 1e7 | 240 MB | 0.0268 | 3.74×10⁸ | 9.0 | 5.3 ms | 14.4 ms | 8.0 MiB | **MEASURED** |
| 100M | 1e8 | 2.4 GB | 0.182 | 5.51×10⁸ | 13.2 | 46 ms | 129 ms | 8.0 MiB | **MEASURED** |
| 1B | 1e9 | 24 GB | 1.81 | 5.54×10⁸ | 13.3 | 464 ms | 1.28 s | 8.0 MiB | **MEASURED** |
| 10B | 1e10 | 240 GB | 17.44 | 5.73×10⁸ | 13.8 | 4.59 s | 12.67 s | 8.0 MiB | **MEASURED** |
| 100B | 1e11 | 2.4 TB | **172.1** | **5.81×10⁸** | 13.9 | 45.7 s | 125.8 s | 8.0 MiB | **MEASURED** |
| 1T | 1e12 | 24 TB | **1721 (est.)** | 5.81×10⁸ | | | | | **`EXTRAPOLATED_FROM_100B` — not measured** |

Generation is ~73% of per-thread time. Kernel-only ~1.8×10⁹ rows/s/thread-equivalent is still not a unique-row DRAM scan: the unique bytes are produced, not loaded. 1T unique B in 60 s needs 1.67×10¹⁰ unique rows/s (**29× short**). Bounded RSS (~8 MiB) at 100B is the streaming proof.

### Category C — CASE WHEN + NULL + 12.5% selectivity (`sel=1250`)

| Scale | Seconds | Unique rows/s | Count | RSS | Status |
|---|---:|---:|---:|---:|---|
| 10M | 0.0238 | 4.20×10⁸ | 1 092 544 | 6.9 MiB | **MEASURED** |
| 100M | 0.225 | 4.44×10⁸ | — | 6.9 MiB | **MEASURED** |
| 1B | 2.07 | 4.82×10⁸ | — | 6.9 MiB | **MEASURED** |
| 10B | 20.46 | 4.89×10⁸ | — | 6.9 MiB | **MEASURED** |
| 100B | **205.0** | **4.88×10⁸** | — | 6.9 MiB | **MEASURED** |
| 1T | **2050 (est.)** | 4.88×10⁸ | | | **`EXTRAPOLATED_FROM_100B` — not measured** |

Selectivity at 10M / 4 threads (`results/category_c_selectivity.json`):

| sel (of 10 000) | Nominal | Count | Seconds | rows/s |
|---|---:|---:|---:|---:|
| 100 | 1% | 87 890 | 0.018 | 5.60×10⁸ |
| 1250 | 12.5% | 1 092 544 | 0.022 | 4.56×10⁸ |
| 5000 | 50% | 4 376 917 | 0.049 | 2.04×10⁸ |

Higher selectivity costs more digest work. Unpredictable SplitMix64 bits: no periodic branch cheat.

---

## 5. Multicore scaling (oversubscription labeled)

4 physical/quota cores. **8 and 16 threads are oversubscribed** and listed separately.

### Category A, n = 100M logical (unique 65 536)

| Threads | Seconds | rows/s | vs 1 thread | Oversubscribed |
|---|---:|---:|---:|---|
| 1 | 0.180 | 5.56×10⁸ | 1.00× | no |
| 2 | 0.085 | 1.17×10⁹ | 2.11× | no |
| 4 | 0.047 | 2.12×10⁹ | 3.82× | no |
| 8 | 0.042 | 2.41×10⁹ | 4.33× | **yes** |
| 16 | 0.042 | 2.39×10⁹ | 4.31× | **yes** |

### Category B, n = 10M unique

| Threads | Seconds | rows/s | vs 1 thread | Oversubscribed |
|---|---:|---:|---:|---|
| 1 | 0.072 | 1.39×10⁸ | 1.00× | no |
| 2 | 0.037 | 2.73×10⁸ | 1.97× | no |
| 4 | 0.027 | 3.67×10⁸ | 2.64× | no |
| 8 | 0.030 | 3.34×10⁸ | 2.40× | **yes** |
| 16 | 0.034 | 2.97×10⁸ | 2.14× | **yes** |

B scales worse than A (generation + shared-memory traffic). Oversubscription does not help.

---

## 6. Equivalent baselines (identical semantics, 10M native / 1M Python)

Counts at 10M Category B all matched **2 188 449**. Category A counts matched **2 158 148**.

| Engine | Cat A rows/s | Cat B rows/s | Cat C rows/s | Notes |
|---|---:|---:|---:|---|
| C gcc `-O3 -march=native` | 1.15×10⁹ | 5.38×10⁸ | 4.76×10⁸ | Track 6 engine |
| C clang `-O3 -march=native` | 1.22×10⁹ | 5.55×10⁸ | 5.09×10⁸ | Same kernels, same digest as gcc on 100M B (`74fc8951…`) |
| C++20 g++ / `std::thread` | 1.86×10⁹ | 4.46×10⁸ | 4.66×10⁸ | Inner kernels = C; clang++ **unavailable** (`<cinttypes>` missing) |
| Rust `rustc -C opt-level=3 -C target-cpu=native` | 2.77×10⁸ | **6.32×10⁸** | **9.44×10⁸** | Independent scalar; faster on B/C at 10M (less AVX digest overhead on tiny N). Slower on A (no AVX-512 tile) |
| PyArrow 27.0.0 | — | 2.28×10⁵ at 1M | — | Chunked generation dominates |
| Polars 2.2.0 | — | 2.17×10⁵ at 1M | — | Same |
| DuckDB 2.0.1 | — | 2.31×10⁵ at 1M | — | Arrow chunks + DuckDB filter; wrap64 in numpy for exactness |
| Spark / pyspark | — | — | — | **`PENDING_HOST_SPARK`**. Host: `python3 rattle_trillion_row/baselines/spark_runner.py --n 1000000 --cat B` |

Python library rows/s are **not** comparable to the C unique-stream rate: they include a slow Python SplitMix64 fill. That is reported honestly rather than pretending DuckDB scanned 1T.

---

## 7. Bottlenecks (compute vs bandwidth vs cache vs quota)

1. **vCPU quota is 4.** There is no 16-core machine here. 8/16-thread numbers are oversubscribed.
2. **Category A** is L2-resident (tile 1.57 MiB < 2 MiB L2). Bottleneck is per-survivor SplitMix digest + predicate, not DRAM. STREAM 52 GB/s is irrelevant for A.
3. **Category B/C** unique bytes at 5.8×10⁸ rows/s × 24 B ≈ **14 GB/s**, under the 36–52 GB/s STREAM band. Bottleneck is **SplitMix64 generation** (~73% of time), not memory bandwidth.
4. **1T in 60 s is not achieved.** Gaps: A 6.7×, B 29×, C 34×, from 100B linear extrapolation.
5. Anti-DCE digest is on every measured run (volatile sink + printed hex). Removing it would inflate A; we did not.

---

## 8. Verification coverage

| Check | Result |
|---|---|
| pytest `rattle_trillion_row/tests` | **26 passed, 0 skipped, 0 failed** |
| Python oracle vs C (scalar/AVX2/AVX-512, 1 and 4 threads) at 20k | exact digest/count/sum/idx_xor |
| 10M Python oracle vs C for A, B, C | exact |
| 100M gcc vs clang vs C++ vs Rust | exact digest/count/idx_xor |
| 1B Category B | `idx_xor == XOR[0, 1e9)`, `rows_seen == n`, digest ≠ 0 |
| 1T partition math | `split_range(10**12, t)` covers `[0,n)` with no gaps; XOR of intervals = `xor_range(n)` |
| Negative controls | (1) off-by-one partition gap, (2) dropped NULL mask, (3) unbounded `a*3+b` instead of wrap64 — all caught |
| Spec lock | `kernels/spec_lock.sha256` SHA-256 of every `.rt`/`.antt` |

---

## 9. Reproducing

```bash
python3 rattle_trillion_row/demo.py          # probe + 10M oracle + showcase
python3 rattle_trillion_row/hw_probe.py      # STREAM + storage + CPU/cgroup
python3 rattle_trillion_row/build.py         # gcc/clang/g++/rustc artifacts
python3 -m pytest rattle_trillion_row/tests  # 26 core checks, 0 skips
python3 rattle_trillion_row/bench_trillion.py
python3 rattle_trillion_row/verify_on_host.py  # PENDING here; theorem+verdict on host
```

Host with Rattle:

```bash
export RATTLE_ROOT=/path/to/rattle
export RATTLE_BIN=$RATTLE_ROOT/build/rattle
python3 rattle_trillion_row/verify_on_host.py
```

Host with Spark:

```bash
python3 rattle_trillion_row/baselines/spark_runner.py --n 1000000 --cat B
```

Artifacts: `results/*.json`, `results/*.csv`, `scaling_chart.svg`.

---

## 10. What we did not claim

- We did **not** scan 1 000 000 000 000 unique rows in 60 seconds.
- Category A 1T is **`EXTRAPOLATED_FROM_100B`** (100B was measured in 40.0 s).
- Category B/C 1T are **`EXTRAPOLATED_FROM_100B`** (172 s / 205 s measured at 100B).
- Rattle `verdict -O3` was **not** executed on this VM.
- Spark was **not** executed (`PENDING_HOST_SPARK`).
- clang++ C++20 baseline was **not** built (missing libc++ headers); g++ C++20 was.
