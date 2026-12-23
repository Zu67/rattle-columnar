# `rattle_simd_compress` Frozen Contract (Milestone G2-A)

Pre-proved, **strictly additive** 8-lane AVX-512 compaction library crate for Project A & Project B `Filter` pipelines.
Frozen G1 `rattle_simd_lib@481730969a399ec31a7795ecdb02866b8e410abc` is **untouched**.

## Crate Metadata

- **Crate name:** `rattle_simd_compress`
- **Root source:** `rattle_simd_compress/src/lib.rt`
- **AnTT spec module:** `Rattle.rattle_simd_compress.specs` (`rattle_simd_compress/specs/Lib.antt`)
- **AnTT proof module:** `rattle_simd_compress/proofs/Lib.antt`
- **Target processor:** `x86-64-v4+vbmi2+vnni+vpopcntdq` (with `x86-64-v3` on `popcount8` and `v_compress_mask`)
- **Trust invariants:** `#![never_panics]`, every exported function is `#[total] #[never_panics]`, zero `axiom`/`admit`/`sorry`/`postulate`/`unsafe`/`trusted`.

## Shared 8-Lane Nullable Tile Contract (`K = 8`)

Exact ABI match to G1 `rattle_simd_lib`:
- **`i64` tile:** `vals: [i64; 8]`, `valid_mask: u8` (LSB-first lane bits `0..7`)
- **`i32` tile:** `vals: [i32; 8]`, `valid_mask: u8` (LSB-first lane bits `0..7`)
- **Returned count type:** `usize` (`0..=8`) so callers can index output slices/arrays and advance `out_pos += count` directly in `Filter` batch loops without casts.

## Exported Primitives

| Function | Signature | Hardware ISA | Exported Postcondition (`Rattle.rattle_simd_compress.specs`) |
|---|---|---|---|
| `popcount8` | `(mask: u8) -> usize` | `and` + `popcnt` (`x86-64-v3`) | `popcount8_post mask result` |
| `v_compress_i64` | `(out: &mut [i64; 8], a: &[i64; 8], mask: u8) -> usize` | `kmovq` + `vmovdqu64` + `vpcompressq{z}` + `popcnt` (`x86-64-v4`) | `v_compress_post a.now mask out.new result` |
| `v_compress_i32` | `(out: &mut [i32; 8], a: &[i32; 8], mask: u8) -> usize` | `kmovq` + `vmovdqu32` (`ymm`) + `vpcompressd{z}` + `popcnt` (`x86-64-v4`) | `v_compress_post a.now mask out.new result` |
| `v_compress_mask` | `(valid_mask: u8, sel_mask: u8) -> u8` | `and` + BMI2 `pext` (`x86-64-v3`) | `v_compress_mask_post valid_mask sel_mask result` |

## Universal Compaction Specifications (`Rattle.rattle_simd_compress.specs`)

- **`popcount8_spec : ℕ → ℕ`** — exact count of set bits in `0..8`.
- **`filter_lanes : List ℤ → ℕ → List ℤ`** — exact order-preserving list of `lane_z a k` for `k = 0..7` where `test_bit mask k ≡ true`.
- **`prefix_n : List ℤ → ℕ → List ℤ`** — first `n` lanes of `out`.
- **`suffix_zero : List ℤ → ℕ → Type 0`** — `∀ k, count ≤ k → k < 8 → lane_z out k ≡ pos 0` (guaranteed by zero-masked `vpcompress{q,d}{z}`).
- **`v_compress_post a mask out count`:**
  1. `count ≡ popcount8_spec mask`
  2. `count ≤ 8`
  3. `prefix_n out count ≡ filter_lanes a mask`
  4. `suffix_zero out count`
- **`v_compress_mask_post valid_mask sel_mask res`:**
  1. `res < 256`
  2. `bits_prefix res (popcount8_spec sel_mask) ≡ filter_bits valid_mask sel_mask`
  3. `mask_suffix_zero res (popcount8_spec sel_mask)` (upper bits `count..7` are `false`)

## Zero-Assembly Composition Reference

`rattle_simd_compress/harness/` composes `rattle_simd_lib` (`v_cmp_gt_i64`, `v_cmp_gt_i32`, `v_kleene_and`) with `rattle_simd_compress` (`v_compress_i64`, `v_compress_i32`, `v_compress_mask`) to prove end-to-end nullable 8-lane `Filter` tiles (`filter_nullable_tile_i64` and `filter_nullable_tile_i32`) with **0 `RattleAssembly` imports**.

## One-Line Repro & Verification Command

```bash
python3 rattle_simd_compress/verify_simd_compress.py --mutations
```

This runs:
1. Zero-escape-hatch trust audit across all `.rt`/`.antt` files + zero-`RattleAssembly` check in `harness/`.
2. `verify_library` on `rattle_simd_lib` (unchanged G1 dependency) and `rattle_simd_compress`.
3. `rattle verdict -O3` on the zero-assembly nullable `Filter` composition harness.
4. `objdump -d` audit confirming `vpcompressq`, `vpcompressd`, `popcnt`, `pext`, `vpcmpltq`, `vpcmpltd` are emitted, `0` unsigned vector compares (`vpcmpltu*`/`vpcmpgtu*`), and `0` `core::panicking::abort`.
5. Exhaustive runtime verification: all 256 masks for `popcount8`/`v_compress_i64`/`v_compress_i32`, all 65,536 `(valid_mask, sel_mask)` pairs for `v_compress_mask`, plus nullable `i64`/`i32` `Filter` composition tests.
6. 5 negative semantic mutations (`mut1`–`mut5`), asserting 5/5 are rejected by `rattle theorem`.
