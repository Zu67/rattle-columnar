# ARM NEON Portability Feasibility Study (Track 3)

This note is an engineering feasibility study, not a port. It separates **upstream Rattle (`anthropics/rattle`) x86-64 limits** from **what `Zu67/rattle-columnar` would have to add** for an AArch64 / NEON (and later SVE) candidate family. Observations about this VM's CPU and the missing `rattle` binary are in `TRACK3_REPORT.md`.

Sources consulted:

- This repo: `rattle_simd_lib/`, `rattle_simd_compress/`, `rattle_simd_perf/`, `phase3/` (`asm fn` templates, `for "x86-64-v3"` / `for "x86-64-v4+vbmi2+vnni+vpopcntdq"`, AnTT `RattleAssembly.*` proofs).
- Upstream `anthropics/rattle` (reachable as public GitHub, 2026-12-21): README, `rattle/compiler/backend/refinement/README.md` + `DETAILS.md`, `rattle/examples/zlib` inline-asm write-up, `rattle/tests/programs/asm_identity`. The `x86-model/` tree is named as the processor/Linux model; Lean/AnTT twins live there.

---

## 1. Upstream Rattle (`anthropics/rattle`) x86-64 limitations

These are **compiler and model constraints**. A NEON port of columnar kernels cannot be “just another `asm fn`” until they move.

### 1.1 Compiler backend target

Rattle’s verified backends lower MIR to **x86-64 Linux executables**. The README’s own open questions include:

> **More targets**: How should library crates be proven across multiple target architectures and operating systems? We currently only support x86-64 Linux with no glibc.

`IsCompiledFrom` (refinement README) is a theorem that every fair run of the **executable** corresponds to a fair MIR run **on the model of x86-64 and Linux**. There is no AArch64 codegen backend, no AArch64 object format, and no `rattle verdict` processor string for `aarch64-linux`.

Processor strings used in this repo and upstream examples:

| String | Meaning in this repo |
|---|---|
| `x86-64-v3` | AVX2 / YMM (`vpcmpgtq`, `vmovmskpd`, …) |
| `x86-64-v4+vbmi2+vnni+vpopcntdq` | AVX-512F/VL/DQ/BW + VBMI2 + VNNI + VPOPCNTDQ |

`DETAILS.md` states that if `RuntimeConfig.uses_avx512` is set (only via `--processor`), the **host is assumed** to have `HasAvx512` and Linux must enable it. The executable **neither tests for that nor records it**. On another CPU, even x86-64-v4, it may die by `SIGILL`. There is no equivalent of `getauxval` / CPUID inside a verdict binary.

### 1.2 Inline `asm fn` and the SMT / assembly layer

An `asm fn` has three pieces that must agree:

1. A Rattle body (the MIR twin).
2. A `machine_code [ … ]` block over **x86-64 mnemonics**.
3. An AnTT `Implements` proof against `RattleAssembly` (lanes, k-masks, `with_bits`, `tabulated` fills, System-V register assignment).

Upstream’s smallest example is still x86:

```rattle
asm fn same(x: u8) -> u8
    ensures { result ≡ x }
    for "x86-64-v3" { specs.copy }
{ x }
```

Mnemonics imported in this repo (`RattleAssembly.Mnemonics`) are x86-64 only: VEX `vmovdqu`/`vpand`/`vpcmpgtq` on YMM, AVX-512F `vmovdqu64`/`vpcmpltq`/`kmovw`/`kandw` on ZMM, `vzeroupper`, `ymm*` / `zmm*`, GPRs `rdi,rsi,rdx,rcx,r8,r9,rax`. The assembly proof engine reasons about:

- **EVEX / VEX encodings** and 256/512-bit `lane size64`.
- **opmask registers** `k1`/`k2` (`kmovw`, `kandw`) — Intel AVX-512F, not ARM.
- **System V AMD64** argument placement (`rdi` = first pointer, `rsi` second, …) as used in `PredTileAvx2.antt` / `PredTileAvx512.antt` (`s.general rdi ≡ entry.general rdi`, etc.).

There is no modeled `ld1` / `cmeq` / `vtbl` / `bsl` / SVE `whilelt` / `compact`. An AnTT proof of a NEON `asm fn` would require a new `RattleAssembly` ISA module and a new small-machine semantics, not a template substitution.

### 1.3 Calling conventions and stdlib

- Verdict binaries are **static-PIE, musl, zero glibc** (`phase1` / `PHASE3_REPORT.md`). Linux syscalls go through `std::os::linux` (`pread64`/`pwrite64`, `memfd`, …).
- The refinement theorem assumes **Linux 6.18-shaped** syscall behaviour, x86 vDSO `clock_gettime`, `ulimit -s` stack story, and the x86-TSO memory model (`x86-model`).
- AAPCS64 (X0–X7 arguments, V0–V7 SIMD, X30 LR, 16-byte SP alignment) is not in the model. An AArch64 backend would need a new ABI table (`../abi/tables/model` in DETAILS.md’s reading list is x86-shaped).
- `std` assumes an x86-64 Linux process. There is no `std::os::linux` AArch64 variant in the public README, and no macOS / Windows target.

### 1.4 What this implies

Until upstream grows (a) an AArch64 MIR→machine backend, (b) an AArch64 + Linux (or Darwin) process model, and (c) NEON/SVE mnemonic + lane lemmas, **Rattle-verified NEON `asm fn`s are out of scope**. Columnar kernels can still have **portable scalar Rattle** (MIR, `#[total]`, AnTT specs) that a future backend would compile; the SIMD twins cannot be proved at the machine-code level today.

---

## 2. `Zu67/rattle-columnar` repo-level portability requirements

Track 3’s dispatcher and candidate schema are designed so a later NEON family can be added **additively** under `rattle_hw_dispatch/` without touching `phase1/`…`rattle_simd_perf/`.

### 2.1 Portable scalar / IR abstraction

Keep one Level-5 spec (`candidates/specs/Lib.antt`: `fused_expected` + `fused_reduce` + `IsPredTile`) independent of ISA. Every candidate, including a future `fpr_i64.neon`, must prove `fused_fpr_post`.

Practical split:

| Layer | Today (x86) | NEON path |
|---|---|---|
| Spec | `fused_fpr_post` | unchanged |
| Portable IR | Rattle scalar / branchless / unroll | same `.rt` bodies; backend would emit AArch64 |
| ISA tile | `avx2_pred_tile` / `avx512_pred_tile` `asm fn` | new `neon_pred_tile` only after upstream models NEON |
| Empirical C | `kernels.c` with target attributes | `kernels_neon.c` with `arm_neon.h`, skipped on this x86 VM |

The Track 4 fields already allow `target_isa` extension **if** Track 4 agrees to add `"neon"` / `"sve"`; until then NEON stays a documented future ISA, not a manifest row (the schema enum is closed: `scalar`, `avx2`, `avx512f`, `avx512vl_bw_dq`, `avx512_vbmi2`).

### 2.2 NEON 128-bit, 2×`i64` lanes, no `vpcompressq` / k-masks

NEON ASIMD is 128-bit. For i64 that is **2 lanes**, vs AVX2 **4** and AVX-512 **8**. A 2048-row tile that is 256 mask bytes on x86 (8 lanes × 256 iterations) would be **1024 iterations of 2 lanes**, or a 256-row tile with a different `IsPredTile` parameter.

There is **no native `vpcompressq`** and **no k-mask registers**. Compaction options:

1. **Pairwise `vtbl` / `tbl` shuffle** using a 16-byte compress table indexed by a 2- or 4-bit mask (fine for 2×i64; tables explode at 8 lanes).
2. **Prefix-sum of the predicate** + scatter/store: `cnt = vaddvq` / pairwise add, then store selected lanes. Matches the C `ctz` loop used in `hw_avx2`.
3. **SVE `compact`** (see §2.4) when `HWCAP_SVE` is set — closest ISA analogue to `vpcompressq`.

Predicate combination that is `kandw` on AVX-512F becomes `vand` / `bsl` on NEON plus a horizontal `vmovn`/`shrn` to pack 2 bits into a mask byte. `IsPredTile` can stay “byte j holds 8 row bits”; the NEON kernel would produce those 8 bits from **four** 2-lane compares, same as AVX2 produces them from two 4-lane compares. That is a **parameterized tile width**, not a spec change.

### 2.3 AArch64 runtime detection

x86 dispatch uses CPUID + XGETBV (`cpuid_probe.c`) and `/proc/cpuinfo` fallback (`cpuid.py`). On AArch64 the equivalent is:

```c
#include <sys/auxv.h>
#include <asm/hwcap.h>
unsigned long hw = getauxval(AT_HWCAP);
int neon = (hw & HWCAP_ASIMD) != 0;
int sve  = (hw & HWCAP_SVE) != 0;      /* AT_HWCAP */
int sve2 = (getauxval(AT_HWCAP2) & HWCAP2_SVE2) != 0;
```

`cpuid.py` already treats `arch in {aarch64, arm64}` as **scalar-only** (all x86 SIMD flags cleared). A NEON port would:

- add `CpuProfile.flags` entries `asimd`, `sve`, `sve2` (not CPUID names);
- keep `Dispatcher.check_candidate`’s “non-x86 ⇒ only `target_isa=scalar`” until those flags and a `target_isa=neon` value exist;
- **never** run x86 `asm fn` verdict binaries on ARM (`SIGILL`).

This VM is x86-64 (Intel Xeon, KVM) with AVX2 and AVX-512 including VBMI2; it cannot execute NEON. C NEON kernels should be compiled with a cross toolchain (`aarch64-linux-gnu-gcc`) or skipped — same pattern as “skip AVX-512 when CPUID lacks `avx512f`”.

### 2.4 Parameterized `.antt` proof templates

`phase3/templates/avx2_pred_tile.rt` and `avx512_pred_tile.rt` already parameterize **broadcast constants** (100 / 500) and share `IsPredTile`. A NEON template would add:

- `LANES : ℕ` (2 for NEON, 4 for AVX2, 8 for AVX-512, `VL/64` for SVE).
- `mask_byte` built from `LANES`-bit chunks (today: 8 bits from one AVX-512 compare, or 4+4 from AVX2 `vmovmskpd`).
- Lane lemmas in `RattleAssembly.Proofs.Lanes` for 128-bit `size64` with `k < 2`.

Those lemmas **do not exist** until the assembly model grows. Until then, the portable proof is the **scalar Rattle body** of each `asm fn` (already required: the Rattle twin of `avx2_pred_tile` is an 8-lane `pred_byte_ref` loop). A NEON Rattle body can be written today; its machine-code `Implements` proof cannot.

### 2.5 SVE / SVE2 forward path

SVE is the realistic “AVX-512 of ARM”:

| AVX-512 | SVE2 |
|---|---|
| 512-bit ZMM, 8×i64 | VLEN 128–2048 bits, `svcntd()` i64 lanes |
| `k` masks | predicate registers `svbool_t` |
| `vpcompressq` | `svcompact` |
| `vpcmpltq` | `svcmplt` |

A future `target_isa=sve2` candidate would use `getauxval(AT_HWCAP2)` and a **VLEN-parameterized** spec (`(j : ℕ) → j < n / svcntd → …`) rather than a fixed 2048-row / 256-byte tile. That is a bigger spec change than NEON. Recommendation: **NEON first as a fixed 2-lane tile** (matches AVX2’s “fixed width, scalar tail”), SVE second as a separate kernel with an explicit VLEN requires-clause.

---

## 3. Recommended sequencing (no work in this PR)

1. Keep Track 3’s shared spec and dispatcher **ISA-agnostic at the spec layer** (done).
2. Do not add fake `neon` rows to `candidates_manifest.json` until a C kernel exists that was compiled and parity-checked on an AArch64 host.
3. Upstream ask: AArch64 backend + NEON mnemonic subset + AAPCS64 ABI table, **or** a documented “MIR-only portable subset” that `rattle theorem` checks without `asm fn`.
4. Repo-level: `cpuid.py` ARM flags + `kernels_neon.c` behind `target_isa` once Track 4 opens the enum.
5. Do not attempt to reinterpret `vpcompressq` proofs as `svcompact`; the AnTT assembly jobs are x86-byte-exact.

Until (3) lands, the only ARM-portable verified artifact in this repo is the **scalar / branchless / unrolled Rattle** family, which already proves `fused_fpr_post` without SIMD.
