# Track 3 Report: Hardware-Specific Optimization & Multi-Implementation Dispatch

**Repo:** `Zu67/rattle-columnar`  
**Branch:** `feat/track3-hw-dispatch` (strictly additive under `rattle_hw_dispatch/`)  
**Date of this VM run:** 2026-12-21  

This report records **exactly what ran on this VM**. It does not invent `rattle theorem` / `rattle verdict` timings. The `rattle` binary is **not installed** here.

---

## 1. What was added

All new files live under `rattle_hw_dispatch/`. `git diff main -- phase1/ phase2/ phase3/ rattle_simd_lib/ rattle_simd_compress/ rattle_simd_perf/` is empty.

| Deliverable | Location |
|---|---|
| Shared Level-5 spec (filter + masked project + wrapping reduce) | `candidates/specs/Lib.antt` |
| Rattle candidates (scalar, branchless, AVX2 `asm fn`, AVX-512 `asm fn`, unroll 2/4, tiled, bounds-elim) | `candidates/*.rt`, `candidates/src/lib.rt` |
| AnTT proofs / loop invariants / Architecture B tile proofs | `candidates/proofs/`, `candidates/*.antt` |
| C/C++ microbenchmark kernels (`gcc`/`clang` `-O3`, **per-ISA TUs**) | `candidates/kernels_{scalar,avx2,avx512f,avx512_vl_bw_dq,avx512_vbmi2,dispatch}.c` |
| Track 4 schema | `metadata.py`, `candidates_manifest.json` |
| CPUID probe + Python wrapper | `cpuid_probe.c`, `cpuid.py` |
| Verified-only dispatcher + cache | `dispatcher.py` |
| Unit tests (mocked CPUs) | `tests/test_hw_dispatch.py` |
| ARM NEON feasibility | `ARM_NEON_FEASIBILITY.md` |
| Driver | `verify_hw_dispatch.py` |

Kernel (Arrow LSB-first NULL bitmap on `b`):

```text
SELECT compact(a * 3 + b), SUM(a * 3 + b)
WHERE a > 100 AND c < 500 AND b IS NOT NULL
```

Wrapping i64 arithmetic matches phase2/phase3 `wrapping_mul` / `wrapping_add`.

### Trusted Computing Base

`VerificationStatus.VERIFIED` applies only to proved Rattle `.rt`/`.antt` artifacts after `rattle theorem` **and** `rattle verdict` with `harness_exit == 0`. C kernels are **never** marked `verified`; they carry `c_kernel_status=unverified_c_baseline`.

TCB (not in the proof): Python dispatcher, `cpuid_probe.c` (CPUID+XGETBV), C baselines, OS/kernel/compiler/libc/CPU, and the host `rattle` binary when status is `verified`.

### ISA gating (ReviewBot P1)

C kernels are compiled as **separate translation units** with file-level flags (`-mavx2 -mno-avx512*` for AVX2; `-mavx512f -mno-avx512vl/bw/dq` for `avx512f`). `objdump -d` of `hw_avx2` and scalar symbols must show **zero EVEX / zmm / k-masks** under both gcc and clang. Rattle `x86-64-v3` tiles use VEX `vmovdqu`/`vpand` (not EVEX `vmovdqu64 ymm`/`vpandq`). Rattle + C `avx512f` use `kmovw`/`kandw` (AVX-512F), not `kmovq`/`kandq` (BW).

---

## 2. This VM (observed, not assumed)

| Item | Observed value |
|---|---|
| OS | Linux 6.12.120+ (x86_64) |
| CPU | Intel(R) Xeon(R) Processor, GenuineIntel, family 6, model 207, stepping 2 |
| Topology | 4 vCPU, 1 thread/core, KVM hypervisor |
| Caches (sysfs / `lscpu`) | L1d 48 KiB × 4 (192 KiB total), L2 2048 KiB × 4 (8 MiB), L3 320 MiB, line 64 B |
| Memory | MemTotal 16387308 kB |
| CPUID (native `libcpuid_probe.so` + XGETBV) | `sse4_2`, `popcnt`, `bmi2`, `avx2`, `avx512f`, `avx512vl`, `avx512bw`, `avx512dq`, `avx512_vbmi2`; `os_avx=true`, `os_avx512=true` |
| `/proc/cpuinfo` also lists | `avx512vbmi`, `avx512_vnni`, `avx512_vpopcntdq`, `avx512_bitalg`, AMX, … |
| gcc | 13.3.0 |
| clang | 18.1.3 |
| python3 | 3.12.3 |
| pytest | 9.2.0 (23 passed) |
| **rattle** | **not on PATH; `RATTLE_BIN` unset; `/workspace/rattle-eval/prebuilt/.../rattle` absent** |

CPUID source string from `cpuid.py`:

```text
x86_64:GenuineIntel:f6mcfs2:l1=48:l2=2048:l3=327680:avx2,avx512_vbmi2,avx512bw,avx512dq,avx512f,avx512vl,bmi2,popcnt,sse4_2
```

No `cpufreq` sysfs on this guest, so frequency downclocking was **not** read from RAPL/`scaling_cur_freq`. It can only be inferred indirectly from ns/row (see §5).

---

## 3. Rattle verification status (host box required)

`verify_hw_dispatch.py` audited **21** `.rt`/`.antt` files: **0** `axiom` / `admit` / `sorry` / `postulate` / `unsafe` / `trusted` tokens.

It did **not** run `rattle theorem` or `rattle verdict -O3`. Manifest `verification_status` is `pending_host_rattle` for every candidate. `spec_sha256` of `candidates/specs/Lib.antt` on this tree:

```text
74f2e30fab38d957180ab9fea9f8bc7a11e2cf53647053d5f213907b4aff8d5e
```

### Host-box commands (when `rattle` is installed)

```bash
export RATTLE_BIN=/path/to/rattle          # or use phase2/rattle_driver.py defaults
python3 rattle_hw_dispatch/verify_hw_dispatch.py --rattle-only
```

That path calls `phase2/rattle_driver.py`:

1. `rattle theorem` via `verify_library` on crate `hw_dispatch` (`candidates/src/lib.rt`) with specs `Lib.antt` and proofs `Invariants.antt` + `PredTileAvx2.antt` + `PredTileAvx512.antt` + `Lib.antt`, processor `x86-64-v4+vbmi2+vnni+vpopcntdq`.
2. `rattle verdict -O3` on `candidates/harness/src/main.rt`.

On success, re-run without `--rattle-only` so the manifest flips to `"verified"`. Until then the production dispatcher (`require_verified=True`) **refuses** every candidate — that is intentional.

---

## 4. C parity (this VM)

Compiled with `-O3 -mavx2 -mavx512f -mavx512vl -mavx512bw -mavx512dq`. AVX-512 variants use `__attribute__((target(...)))` so they exist in the `.so` even on hosts that would skip them at runtime. This VM has the flags, so all ISA kernels ran.

`verify_hw_dispatch.py --quick` plus an extra Python sweep (`n ∈ {8,9,64,65,4096,4100}`, selectivities 1%/25%/90%) compared every C symbol to the Python golden (`reference.py`). **All matched** written count, compact prefix, and wrapping sum.

Full benches (`results/bench_gcc.json`, `results/bench_clang.json`): **336 measurements × 2 compilers, `parity_ok: true` on every row**.

---

## 5. Empirical numbers (this VM, `clock_gettime(CLOCK_MONOTONIC)`, median)

Workload: 10% NULL bits, remaining rows tuned so target selectivities are 1%, 12.5%, 50%, 90%. Repeats = 11, warmup = 2. Bytes in GB/s = `n * 24 + (n+7)/8` (columns a,b,c + bitmap).

Raw JSON: `rattle_hw_dispatch/results/bench_gcc.json`, `bench_clang.json`.

**Post-ISA-split (authoritative for AVX2):** `hw_avx2` is now a dedicated TU compiled `-mavx2 -mno-avx512*`. `objdump -d` shows VEX `c4 … vpbroadcastq %ymm` in `hw_avx2` and EVEX `62 … vmovdqu64 %zmm` + `kmovw` in `hw_avx512f` (gcc and clang). Tables 5.1–5.5 below were measured on the previous globally `-mavx512*`-compiled `.so` (AVX2 contained EVEX) and must **not** be used as AVX2-only numbers.

Post-split full sweep (336 measurements × 2 compilers, every row `parity_ok: true`), CPUID+XGETBV gated:

| compiler | n | sel | AVX2 ns/row | AVX-512F ns/row | 512/AVX2 | winner |
|---|---:|---:|---:|---:|---:|---|
| gcc | 4 096 | 1% | 0.231445 | 0.171143 | 0.739 | AVX-512F |
| gcc | 16 777 216 | 12.5% | **2.369026** | 2.909430 | **1.228** | **AVX2** |
| clang | 4 096 | 12.5% | **0.307617** | 0.310059 | **1.008** | **AVX2** |
| clang | 262 144 | 1% | **0.553673** | 0.559799 | **1.011** | **AVX2** |

AVX2 still wins some (n, selectivity, compiler) points after EVEX was removed. Track 4 must keep measuring.

### 5.1 AVX2 vs AVX-512 — GCC `-O3` (do not assume 512 always wins)

**Selectivity 12.5%** (written counts: 484 / 2022 / 8163 / 32832 / 131731 / 524592 / 2093868):

| n | AVX2 median ns | AVX2 ns/row | AVX-512F median ns | AVX-512F ns/row | 512/AVX2 | AVX2 GB/s | AVX-512F GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 096 | 1 614.0 | 0.3940 | 1 198.0 | 0.2925 | 0.742 | 61.2243 | 82.4841 |
| 16 384 | 6 240.0 | 0.3809 | 4 826.0 | 0.2946 | 0.773 | 63.3436 | 81.9030 |
| 65 536 | 42 897.0 | 0.6546 | 24 349.0 | 0.3715 | 0.568 | 36.8570 | 64.9331 |
| 262 144 | 346 550.0 | 1.3220 | 222 070.0 | 0.8471 | 0.641 | 18.2491 | 28.4785 |
| 1 048 576 | 1 497 729.0 | 1.4283 | 954 293.0 | 0.9101 | 0.637 | 16.8902 | 26.5085 |
| 4 194 304 | 6 013 725.0 | 1.4338 | 3 816 635.0 | 0.9100 | 0.635 | 16.8261 | 26.5123 |
| 16 777 216 | 36 785 213.0 | 2.1926 | 29 640 597.0 | 1.7667 | 0.806 | 11.0031 | 13.6553 |

**Where AVX2 won or tied (GCC, selectivity 1%):**

| n | AVX2 ns/row | AVX-512F ns/row | 512/AVX2 | AVX2 median ns | AVX-512F median ns |
|---:|---:|---:|---:|---:|---:|
| 262 144 | **0.553204** | 0.567383 | **1.026** | 145 019.0 | 148 736.0 |

At 1 048 576 and 4 194 304 rows × 1% the two were within 1% (GCC 512/AVX2 = 0.988 and 0.993). At 16 M × 50% they have nearly converged (2.5900 vs 2.3171 ns/row, 9.31 vs 10.41 GB/s) — DRAM-bound, tile width helps less.

`avx512vl_bw_dq` and `avx512_vbmi2` tracked `avx512f` within a few percent (same `vpcompressq` body, different target attributes). They are dispatch aliases, not a new algorithm.

### 5.2 AVX2 vs AVX-512 — Clang `-O3` (AVX2 wins more often)

**Selectivity 12.5%:**

| n | AVX2 ns/row | AVX-512F ns/row | 512/AVX2 | winner |
|---:|---:|---:|---:|---|
| 4 096 | **0.2783** | 0.3145 | **1.130** | AVX2 |
| 16 384 | **0.2924** | 0.3019 | **1.032** | AVX2 |
| 65 536 | 0.8091 | 0.5277 | 0.652 | AVX-512 |
| 262 144 | 1.1839 | 0.8550 | 0.722 | AVX-512 |
| 1 048 576 | 1.3427 | 0.9418 | 0.701 | AVX-512 |
| 4 194 304 | 1.3369 | 0.9409 | 0.704 | AVX-512 |
| 16 777 216 | 2.1118 | 1.8238 | 0.864 | AVX-512 |

**Selectivity 1%, Clang, AVX2 faster (all three L3-resident / DRAM-entry sizes):**

| n | AVX2 ns/row | AVX-512F ns/row | AVX2 median ns | AVX-512F median ns |
|---:|---:|---:|---:|---:|
| 262 144 | **0.560280** | 0.561581 | 146 874.0 | 147 215.0 |
| 1 048 576 | **0.585324** | 0.587184 | 613 757.0 | 615 707.0 |
| 4 194 304 | **0.569092** | 0.573454 | 2 386 945.0 | 2 405 240.0 |

This is the empirical reason Track 4 must **measure**, not rank ISA by lane width. Likely mix of AVX-512 license / downclock (not directly readable here), `vpcompressq` + tail at ~1% density, and L2/L3 residency: 256K rows × 24 B ≈ 6.3 MiB (L2=8 MiB/core-ish as 4×2 MiB), 16 M × 24 B ≈ 402 MiB (beyond the 320 MiB L3).

### 5.3 Branchless vs scalar (GCC, sel 12.5%)

| n | `scalar_ref` ns/row | `branchless` ns/row | branchless/scalar |
|---:|---:|---:|---:|
| 4 096 | 2.6050 | 1.4231 | 0.546 |
| 1 048 576 | 5.7805 | 1.4391 | 0.249 |
| 16 777 216 | 6.1227 | 2.2493 | 0.367 |

Fused unroll2 tracked branchless (1.4418 ns/row at 4 M). Unroll4 was slower on GCC (more register pressure, still scalar ISA).

### 5.4 Bounds-check elimination

**Clang, sel 12.5%** (expected direction: elim faster):

| n | `scalar_bounds_checked` ns/row | `scalar_bounds_elim` ns/row | extra ns/row for checks |
|---:|---:|---:|---:|
| 1 048 576 | 2.4753 | 2.2772 | **+0.1980** |
| 16 777 216 | 3.0625 | 2.8396 | **+0.2229** |

**GCC inverted this** (checked 3.3247 vs elim 5.7908 ns/row at 1 M). That is an observed codegen effect, not a proof that checks are free. Do not treat the GCC inversion as “checks are profitable”; Clang is the cleaner isolation of the extra tests.

### 5.5 64-byte aligned L1 tiles vs unaligned

Same payload, unaligned pointers offset by 8 bytes. GCC sel 12.5%, 16 M: tiled 6.0683 vs unaligned 6.1149 vs scalar 6.1227 ns/row (noise-scale). Clang 16 M: tiled **2.3597** vs unaligned 2.5677 vs scalar 2.7152 ns/row (tiled ~8% faster than unaligned). These C kernels are still scalar loops with prefetch on the tiled path; they are not AVX-512 aligned loads. The SIMD kernels always use `loadu`/`load` internally as coded.

---

## 6. Dispatcher + unit tests

`tests/test_hw_dispatch.py` (mocked profiles, no real CPUID):

- scalar-only, AVX2-only, AVX-512F-only (excludes VL/VBMI2), full AVX-512+VBMI2, ARM64 (`aarch64` → scalar only)
- `SpecHashMismatch` / `UnverifiedCandidate`
- parity reject of a buggy AVX2 runner
- cache hit, cache fallback when the winner is ISA-ineligible, cache invalidation on digest drift

`python3 -m pytest rattle_hw_dispatch/tests -q` → **33 passed** (dispatcher fail-closed missing runner, on-disk `Lib.antt` mutation, gcc+clang `objdump -d` ISA gating, `hw_kernel_supported` CPUID).

On this VM, `Dispatcher(..., require_verified=False)` with C runners picked `fpr_i64.fused_unroll2` for a 4096-row / ~12.5% smoke payload (empirical min among 12 eligible IDs; parity digest `715a740c16966dd7f2e2d6f435f5929b4b0dd25f3bdc76cbb6f09db0573d7dd7`). With `require_verified=True` and the current manifest, dispatch raises `NoEligibleCandidate` until host-box Rattle flips status.

---

## 7. Additive-diff guard

After this work, the only git paths outside `rattle_hw_dispatch/` that should change are none. Confirm:

```bash
git diff main -- phase1/ phase2/ phase3/ rattle_simd_lib/ rattle_simd_compress/ rattle_simd_perf/ README.md PHASE3_REPORT.md
```

Expected: empty.

---

## 8. Next steps (host box + Track 4)

1. Install / point `RATTLE_BIN` at the evaluation-box `rattle`, run `verify_hw_dispatch.py --rattle-only`, paste **actual** theorem/verdict seconds into this report (do not copy numbers from phase3).
2. `objdump -d` the verdict harness and assert VEX `vpcmpgtq`/`vmovmskpd`/`vmovdqu` and AVX-512F `vpcmpltq`/`kandw`/`kmovw` as in `phase3/verify_pass2.py` (updated mnemonics).
3. Negative mutations of `fused_scalar_ref` / `avx2_pred_tile` / `avx512_pred_tile` (phase3 style) once theorem is in the loop.
4. Track 4 can consume `candidates_manifest.json` + `CandidateRecord`; treat `spec_sha256` as immutable.
5. NEON: see `ARM_NEON_FEASIBILITY.md`. No NEON rows were added to the manifest (no AArch64 host, no upstream AArch64 backend).
