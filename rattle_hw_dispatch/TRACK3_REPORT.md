# Track 3 Report: Hardware-Specific Optimization & Multi-Implementation Dispatch

**Repo:** `Zu67/rattle-columnar`  
**Branch:** `feat/track3-hw-dispatch` (strictly additive under `rattle_hw_dispatch/`)  
**Date of this VM run:** 2026-12-21  

Sections 1–8 record the initial CloudAgent VM build and baseline run (where `rattle` was absent), updated to match the final committed artifacts; **§9 records the authoritative live host-box `rattle` verification** (`verified`, `harness_exit = 0`).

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

C kernels are compiled as **separate translation units** with file-level flags (`-mavx2 -mno-avx512*` for AVX2; `-mavx512f -mno-avx512vl/bw/dq` for `avx512f`). `objdump -d` of `hw_avx2` and scalar symbols must show **zero EVEX / zmm / k-masks** under both gcc and clang. Rattle `x86-64-v3` tiles use VEX `vmovdqu` and `vpandq` (this Rattle release lacks `vpand`; `vpandq` assembles to plain VEX `vandps %ymm`, verified 0 EVEX in the verdict binary). The C `hw_avx512f` baseline uses `kmovw`/`kandw` (AVX-512F), while the Rattle AVX-512 tile uses `kmovq`/`kandq` (this Rattle release lacks `kmovw`/`kandw`), so `fpr_i64.avx512f` requires `avx512f` + `avx512bw` (see §9).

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
| pytest | 9.2.0 (23 passed initially; **35 passed** on final tree in §9) |
| **rattle** | **absent on CloudAgent VM; live host-box verification completed in §9** |

CPUID source string from `cpuid.py`:

```text
x86_64:GenuineIntel:f6mcfs2:l1=48:l2=2048:l3=327680:avx2,avx512_vbmi2,avx512bw,avx512dq,avx512f,avx512vl,bmi2,popcnt,sse4_2
```

No `cpufreq` sysfs on this guest, so frequency downclocking was **not** read from RAPL/`scaling_cur_freq`. It can only be inferred indirectly from ns/row (see §5).

---

## 3. Rattle verification status (completed on host box — see §9)

`verify_hw_dispatch.py` audited **23** `.rt`/`.antt` files: **0** `axiom` / `admit` / `sorry` / `postulate` / `unsafe` / `trusted` tokens.

Live host-box `rattle theorem` and `rattle verdict -O3` have now passed (`harness_exit = 0`; see §9 for exact timings and hashes). Manifest `verification_status` is **`verified`** for all 12 proved Rattle candidates (superseding the earlier CloudAgent VM `pending_host_rattle` state). `spec_sha256` of `candidates/specs/Lib.antt` on this tree:

```text
aa6b8bb048ddfb916b6650e9ab54f43017e021199461c7c29bfbdb3e56f14a69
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
| gcc | 4 096 | 1% | 0.230225 | **0.181885** | 0.790 | **AVX-512F** |
| gcc | 16 777 216 | 12.5% | 2.697596 | **2.230445** | 0.827 | **AVX-512F** |
| clang | 4 096 | 12.5% | **0.306885** | 0.314209 | **1.024** | **AVX2** |
| clang | 262 144 | 1% | **0.558926** | 0.567459 | **1.015** | **AVX2** |

AVX2 still wins several `(n, selectivity, compiler)` points after EVEX was removed (including `gcc` `262 144 @ 1%`, `clang` `4 096 @ 12.5%`, `clang` `262 144 @ 1%`, and `clang` `16 777 216 @ 1%`), though close winner cells are sensitive to shared-box load noise (see §9). Track 4 must keep measuring.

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

`python3 -m pytest rattle_hw_dispatch/tests -q` → **35 passed** (dispatcher fail-closed missing runner, on-disk `Lib.antt` mutation, gcc+clang `objdump -d` ISA gating, `hw_kernel_supported` CPUID, and simulated CPU without `avx512bw`).

With `verification_status = verified` from the live host-box run (§9), `Dispatcher(..., require_verified=True)` accepts verified Rattle candidates on eligible CPUs and still fails closed on unverified/tampered manifests or missing runners.

---

## 7. Additive-diff guard

After this work, the only git paths outside `rattle_hw_dispatch/` that should change are none. Confirm:

```bash
git diff main -- phase1/ phase2/ phase3/ rattle_simd_lib/ rattle_simd_compress/ rattle_simd_perf/ README.md PHASE3_REPORT.md
```

Expected: empty.

---

## 8. Next steps (host box + Track 4)

1. **Done (§9):** Ran `verify_hw_dispatch.py --rattle-only` and full `verify_hw_dispatch.py` with the host-box `rattle` binary and recorded actual theorem/verdict seconds.
2. **Done (§9):** Audited `objdump -d` of the verdict harness binary (`hw_dispatch::avx2_pred_tile::asm-code` has 0 EVEX / 0 `zmm` / 0 k-masks with VEX `vandps %ymm` for `vpandq`; `avx512_pred_tile` emits EVEX `vpcmpltq` + VEX `kandq`/`kmovq` under `avx512f`+`avx512bw`; C `hw_avx512f` emits `kmovw`).
3. Negative mutations of `fused_scalar_ref` / `avx2_pred_tile` / `avx512_pred_tile` (phase3 style) once theorem is in the loop.
4. Track 4 can consume `candidates_manifest.json` + `CandidateRecord`; treat `spec_sha256` as immutable.
5. NEON: see `ARM_NEON_FEASIBILITY.md`. No NEON rows were added to the manifest (no AArch64 host, no upstream AArch64 backend).

---

## 9. Live host-box Rattle verification (2026-12-21)

Host: Intel (family 6, model 207), flags avx2, avx512f/vl/bw/dq/vbmi2; OS XSAVE AVX and AVX-512 enabled. `RATTLE_BIN=/workspace/rattle-eval/prebuilt/x/rattle/rattle/build/rattle`.

### Results

| Step | Result |
|---|---|
| `verify_hw_dispatch.py --rattle-only` | exit 0; Rattle status `verified`; `harness_exit = 0` |
| Library theorem (`verify_library`, crate `hw_dispatch`) | 13.69 s wall (`--rattle-only`); 11.84 s wall in the full run (theorem phase 9.96 s) |
| Verdict harness (`verify_and_build_binary`, crate `harness`) | 5.59 s wall (`--rattle-only`); 5.22 s wall in the full run (harness theorem 2.20 s, verdict 3.00 s) |
| Full `verify_hw_dispatch.py` | exit 0; C parity gcc 48/48, clang 48/48; objdump ISA audit gcc/clang ok; bench parity 336/336 rows per compiler |
| Unit tests (`pytest -v rattle_hw_dispatch/tests`) | 35 passed |
| Trust audit | 0 forbidden tokens across 23 `.rt`/`.antt` files |

Manifest: all 12 proved Rattle candidates have `verification_status = verified`; every `c_kernel_status` is `unverified_c_baseline`.

### Artifact SHA-256

```text
candidates/specs/Lib.antt             aa6b8bb048ddfb916b6650e9ab54f43017e021199461c7c29bfbdb3e56f14a69
candidates/proofs/Lib.antt            3783f920c707073cce3e2255e7ad909143a0e070c7efb901e35252b251e7fd89
candidates/proofs/Invariants.antt     ded85aa8cfca2aebe1d0b46f58511bdec923d403056a488ffdb189a799f50b6e
candidates/proofs/PredTileAvx2.antt   28e7556ba184fe3261615cbbebc5fd4b714560f3f52a318210c32d2087179992
candidates/proofs/PredTileAvx512.antt 8f93618e0de482ae0b6967aeb1f76580cd83020cc1bd1cc9fea3954d318e1902
candidates/src/lib.rt                cb402f4472be6df2aad3cb66c4d3cbeb82400b4303aa8ba04639ba7110cf4295
candidates/harness/src/main.rt       64fe75f7edaf25f741c26480fee726a9ea9882d6c6ce11e65d29185bc6f89d7e
candidates/harness/proofs/Invariants.antt b3d690d1558cc0f4ee9a2c72e10bfb0dec0bccc058aa332016be26ddb5096a3d
candidates/harness/proofs/Lib.antt   b510b8cf4edabe0bf22d3006b57470800382f56961590e5572493810c38efc7d
verdict harness binary               cc3a4fc41f7884ca58d413d7b36d8a63322a6d3d9fdc7cad2d1c67e4a79cb086
```

### What the live `rattle` binary required (changes vs `8058742c`)

- `specs/Lib.antt`: import `≤` (contracts failed with `` `≤` is not in scope ``).
- This release's `RattleAssembly.Mnemonics` has no `vpand`, `kmovw`, or `kandw`. The AVX2 tile uses `vpandq` (64-bit lane AND); the verdict binary encodes it as **VEX** `vandps %ymm` (`c5 fc 54`, `c5 ec 54`), so it stays AVX2-only. The AVX-512 tile uses `kandq`/`kmovq`, which this release models; those are AVX-512BW, so `fpr_i64.avx512f` now requires `avx512f` + `avx512bw`. The C `hw_avx512f` baseline still uses `kmovw`.
- Proofs: loop invariants for the unroll tails, unroll parity conjuncts, explicit case proofs for the branchless / AVX tail / inner-tile / unroll2 loop-preservation lemmas, `fused_expected`/`fused_reduce` step lemmas, and wrapped-add-zero lemmas.
- Verdict harness: `main` returns `u8` (this release does not implement `Termination` for `i64`); the output comparison loop is bounded by `k < 2048` with an inner `k < ps.0` guard, so its invariant is `k ≤ 2048`; new `harness/proofs/Invariants.antt` and `harness/proofs/Lib.antt`, passed by `verify_hw_dispatch.py`.
- `isa_audit.py`: EVEX is checked at each instruction's opcode byte (a displacement byte `0x62` was a false positive); the AVX2 source audit expects `vpandq` and the objdump check on the compiled code remains the encoding authority.

### objdump of the verdict harness

- `hw_dispatch::avx2_pred_tile::asm-code`: 45 instructions, 0 EVEX, 0 `zmm`, 0 k-masks; AND is VEX `vandps %ymm`.
- `hw_dispatch::avx512_pred_tile::asm-code`: EVEX `vpcmpltq zmm -> k`, VEX-encoded `kandq`/`kmovq` (AVX-512BW).
- `fused_avx2` / `fused_avx512`: 0 EVEX.
- C `hw_avx2` (gcc and clang): 0 EVEX, 0 `zmm`, 0 k-masks. C `hw_avx512f`: `kmovw` only.

### Host benchmark summary (n = 16,777,216, selectivity 1%, median)

| Kernel | gcc ns/row | gcc GB/s | clang ns/row | clang GB/s |
|---|---:|---:|---:|---:|
| scalar_ref | 5.382 | 4.48 | 2.301 | 10.49 |
| branchless | 2.490 | 9.69 | 2.924 | 8.25 |
| fused_unroll2 | 2.545 | 9.48 | 3.268 | 7.38 |
| fused_unroll4 | 3.487 | 6.92 | 2.881 | 8.37 |
| avx2 | 1.957 | 12.33 | 1.678 | 14.38 |
| avx512f | 1.609 | 15.00 | 1.853 | 13.02 |
| avx512vl_bw_dq | 1.501 | 16.07 | 1.581 | 15.26 |
| avx512_vbmi2 | 1.329 | 18.16 | 1.546 | 15.61 |

Noise: the box was shared during these runs (load average about 7–12; Track 1 / Track 6 benchmark jobs and a ReviewBot Spark pytest were running). gcc and clang disagree on scalar kernel ordering, so treat absolute timings and cross-compiler rankings as noisy; parity results are unaffected.
