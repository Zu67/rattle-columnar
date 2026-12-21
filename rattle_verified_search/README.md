# Track 4 — Verified Automatic Optimization Search

Bounded, deterministic prototype of an **immutable-spec, formally-gated superoptimizer** for the Rattle columnar kernels in this repository. All code in this directory is **additive**: it does not modify `rattle_simd_lib/`, `rattle_simd_compress/`, `rattle_simd_perf/`, or any other existing tree.

Generated Rattle follows this repo’s conventions: `#![never_panics]`, `#[total]` / `#[never_panics]`, `requires` / `ensures` with `length` / `take` / `≡`, Arrow LSB-first validity bitmaps, `overflowing_*` ANSI arithmetic, AnTT `loop-i` / `loop-i-measure` invariants, and `asm fn` SIMD only on the `simd_avx512` candidates (`rattle_simd_lib` `vpcmpgtq` / `vpcmpltq` / `v_mul_i64_checked`, `x86-64-v4+vbmi2+vnni+vpopcntdq`; note `v_mul_i64_checked` is itself a scalar implementation, and see the masked_reduction caveat below). The `unrolled_4x_branchless_v3` family is 4× unrolled branchless **scalar** targeting `x86-64-v3` — it is not SIMD.

## Architecture

```
                    ┌──────────────────────────────────────┐
                    │  SpecLock (SHA-256 of spec.rt, AnTT, │
                    │  harness, contract, acceptance)      │
                    │  verify_spec_integrity() BEFORE      │
                    │  theorem AND BEFORE bench            │
                    └──────────────┬───────────────────────┘
                                   │ read-only SpecMetadata only
           ┌───────────────────────┼────────────────────────┐
           ▼                       ▼                        ▼
  Deterministic            AI CandidateProvider      Negative controls
  candidate pool           + SandboxGuard            (must NEVER pass)
  (scalar, unroll,         (reject spec writes,      wrong predicate,
   branchless, 3x→lea,     axiom/admit/unsafe,       off-by-one,
   tile 256/2048,          contract weakening)       broken NULL/ovf)
   fused vs unfused,
   unrolled-4x-v3 / AVX-512)
                                   │
                                   ▼
                    ┌──────────────────────────────────────┐
                    │  Verifier gate                       │
                    │  rattle theorem + rattle verdict -O3 │
                    │  + op=1 oracle parity (live)         │
                    │  OR dry-run-ci (c_twin_only,         │
                    │     SIMULATED_CI_ONLY, never rattle) │
                    │  comment-stripped AST + C-twin diff  │
                    │  dry-run CANNOT reject Rattle body   │
                    │  semantics — only --verifier-mode=   │
                    │  rattle verifies Rattle code         │
                    │  never --unproved, never .so         │
                    └──────────────┬───────────────────────┘
                                   │ survivors only
                                   ▼
                    ┌──────────────────────────────────────┐
                    │  Bench: shuffled order, warmup,      │
                    │  p50/p95/mean/95% bootstrap CI,      │
                    │  GB/s, Mrows/s, VmHWM, SHA-256       │
                    │  bit-for-bit vs locked oracle        │
                    │  + native GCC/Clang -O3 -march=native│
                    └──────────────┬───────────────────────┘
                                   ▼
                    Strategy cache ──► held-out reuse by
                    structural signature (not GLOBAL);
                    exe SHA-256 re-checked on every hit
```

## Security model (immutable-spec wall)

1. **Specs are locked.** `spec/spec_lock.json` pins SHA-256 of every spec `.rt`, AnTT postcondition file, loop-invariant template, verifier harness (Rattle + C), `contract.txt`, `acceptance.json`, and `metadata.py`.
2. **`verify_spec_integrity()` is mandatory** before verification and before benchmarking. Flipping one byte of a spec or harness raises `SpecIntegrityError` and the CLI exits non-zero.
3. **Generators never see spec source.** They receive frozen `SpecMetadata` (ids + numeric constants such as `a > 100`, `c < 500`, `* 3`). They cannot rewrite acceptance criteria or the verifier.
4. **Every candidate must embed the locked `requires` / `ensures` block verbatim.** Weakening `ensures { true }` is rejected by the AST/contract gate.
5. **Proof shortcuts are banned** from the benchmark pool: `axiom`, `admit`, `sorry`, `postulate`, `unsafe`, `trusted`, `--unproved`, `extern "C"` `.so` images. Only `rattle theorem` + `rattle verdict -O3` + **op=1 oracle parity** executables may be labeled `rattle_verified=true`. Dry-run-ci is `verification_scope="c_twin_only"` / `rattle_verified=false` and can never stand in for Rattle source verification. **Dry-run verifies only the C twin plus AST/contract syntax; it cannot reject Rattle body-semantics bugs. Only `--verifier-mode=rattle` verifies Rattle code.**
6. **Negative controls must fail.** If any `neg_*` candidate ever passes the gate, the search aborts with `AUDIT FAILED`.
7. **Simulated and real results never mix.** Dry-run cache entries are labeled `SIMULATED_CI_ONLY`. A `RATTLE_VERDICT` run will not read or write that cache.

## Specs (Level-5 functional correctness)

### `filtered_affine_v1`

Canonical columnar query from this repo:

```
SELECT (a * 3 + b) WHERE a > 100 AND b IS NOT NULL AND c < 500
```

Postconditions: exact compacted `i64` values, stable increasing input order, completeness (every match once), Arrow LSB-first NULL bitmap, **overflow-safe** `overflowing_mul`/`overflowing_add` with expanded 0/1 output validity (`out_valid[k]==0` iff `a*3+b` overflowed i64). Poisoned-NULL lanes are excluded by the predicate and cannot raise overflow.

### `masked_reduction_v1`

Conditional masked i64 dot-product:

```
acc += a[i] * b[i]  where a,b valid AND (flags[i] & 1) != 0
```

Postconditions: exact wrapping accumulator, exact sticky overflow flag, completeness, NULL immunity.

## Candidate families

For each spec the generator emits, deterministically:

| id | family |
|---|---|
| `scalar_baseline` | single-loop if-then (proven by locked `invariants.antt` `loop-i`; unproved is a hard audit failure) |
| `unrolled_4x` | 4-wide unroll |
| `branchless_select` | predication / cmov-style |
| `shift_add_strength_reduced` | `3*x` → `(x+x)+x` |
| `tiled_l2_small` / `tiled_l2_large` | tiles 256 / 2048 |
| `fused_streaming` | single-loop streaming (match bound first, still `loop-i`) |
| `unfused_materialized` | materialize predicate, then project |
| `unrolled_4x_branchless_v3` | 4× unrolled branchless scalar (`x86-64-v3`) |
| `simd_avx512` | repo-style `asm fn` + `rattle_simd_lib` (filtered_affine: AVX-512 predicate asm; masked_reduction: see caveat below, scalar-fallback wrapper, SIMD lane products not accumulated) |
| `neg_wrong_predicate` | `>=` vs `>` (or inverted flag) |
| `neg_off_by_one` | drops the last element |
| `neg_broken_null_or_overflow` | skips validity / wraps without a flag |

## CLI

```bash
# From the repository root.
export PYTHONPATH=.

# 1. SpecLock + acceptance oracle (must exit 0).
python3 -m rattle_verified_search verify-lock

# write-lock refuses to overwrite spec_lock.json unless --force-reseal is passed.
# python3 -m rattle_verified_search write-lock --force-reseal

# 2. Offline CI (this CloudAgent VM): C-twin + AST/contract syntax only.
#    Dry-run CANNOT reject Rattle body-semantics bugs; only --verifier-mode=rattle
#    verifies Rattle code. Results stay labeled c_twin_only / SIMULATED_CI_ONLY.
python3 -m rattle_verified_search search \
  --spec all \
  --verifier-mode=dry-run-ci \
  --with-mock-ai \
  --work-dir rattle_verified_search/work \
  --cache-path rattle_verified_search/work/strategy_cache.json

# 3. Live box with a real Rattle toolchain. Proofs are NEVER faked.
#    Missing rattle in this mode is a hard error.
export RATTLE_BIN=/path/to/rattle          # or put `rattle` on PATH
python3 -m rattle_verified_search search \
  --spec all \
  --verifier-mode=rattle \
  --work-dir rattle_verified_search/work-rattle \
  --cache-path rattle_verified_search/work-rattle/strategy_cache.json
```

`--verifier-mode=auto` uses real rattle when `RATTLE_BIN` / `PATH` / the evaluation-box default resolves, otherwise dry-run-ci with a clear `SIMULATED_CI_ONLY` label.

### Unit tests (must be 100% green)

```bash
python3 -m pip install pytest
cd /path/to/rattle-columnar
PYTHONPATH=. python3 -m pytest rattle_verified_search/tests -q
```

Confirm the existing crates are untouched:

```bash
git diff origin/main -- rattle_simd_lib/ rattle_simd_compress/ rattle_simd_perf/ rattle_fused_sota/ README.md
# empty
```

## Live-box rattle notes

`rattle theorem` + `rattle verdict -O3 --processor x86-64-v4+vbmi2+vnni+vpopcntdq` is invoked as an external subprocess. After both succeed, the compiled binary is exercised with `op=1` against killer vectors (empty, single-row, nulls, boundary thresholds, overflow) plus a random workload; bit-exact Python-oracle parity is required **before** `accepted=True`. The driver refuses `--unproved` and `.so` / `--image` in the argument list. Spec AnTT (`specs.antt`) and the locked `spec/*/invariants.antt` (with `{{CRATE}}` substituted) are passed as `--spec` / `--antt`, matching `phase1/rattle_driver.py` and `rattle_simd_lib/verify_simd_lib.py`. SpecLock also pins `verifier/proofs.py`, `verifier/ast_check.py`, `verifier/gate.py`, `candidates/contracts.py`, and `bench/oracle.py`. An unproved `scalar_baseline` is a hard audit failure (non-zero exit).

The live/dry-run runner writes per-candidate `theorem_ok`, `verdict_ok`, `oracle_parity_ok`, `binary_sha256`, and `verification_scope` into the JSON stdout and `{work-dir}/{spec}/report.md`. Dry-run-ci is the path that exercises full random workloads, SHA-256 C-twin parity, cache, and reuse on machines without rattle; those results stay labeled `c_twin_only`. **Dry-run mode verifies only the C twin (`c_twin_only`) and AST/contract syntax — it cannot reject Rattle body-semantics bugs. Only `--verifier-mode=rattle` verifies Rattle code.** Relative `--work-dir` paths are resolved to absolute before live/dry-run runs.

The bench table always includes standalone native GCC and/or Clang `-O3 -march=native` baselines (fused, plus Clang on `scalar_baseline` / `unrolled_4x_branchless_v3` when Clang is present). Native binaries are timed with the **same in-process `op=2` loop** as live Rattle candidates, across the full workload scale including `n=1_000_000`. Those rows are comparison-only and are never selected as the verified winner.

Strategy-cache reuse keys on the structural feature signature (`spec|size|sel_bucket|null_bucket|entropy`, seed excluded) so held-out workloads in the same family hit; there is no `GLOBAL` fallback. The verified binary is copied into `cache_artifacts/`; on every cache hit the SHA-256 of **that cached file** is re-checked (never a rebuild in a different `work_dir`).

`rattle theorem` is passed the locked `spec/*/invariants.antt` as the `Invariants.antt` base; candidate extras may only be appended and must be a strict superset of the locked `loop-i` fields. SpecLock also pins `verifier/ast_check.py` and `verifier/gate.py`. The kernel function must carry **exactly one** `requires` and **exactly one** `ensures`.

## Layout

```
rattle_verified_search/
├── spec/                   immutable specs + SpecLock
├── candidates/             deterministic generator (Rattle + C)
├── verifier/               theorem/verdict gate, AST, dry-run-ci
├── bench/                  oracle, workloads, stats, runner
├── cache/                  JSON strategy cache + unseen reuse
├── plugins/                CandidateProvider, SandboxGuard, mock AI
├── orchestrator.py         lock → generate → verify → bench → cache
├── cli.py                  python3 -m rattle_verified_search
└── tests/                  pytest (tamper, negatives, plugins, e2e)
```

## Disclosure / caveats

- **`masked_reduction_v1/simd_avx512` is a scalar-fallback, non-consuming wrapper.** The 8-lane chunk calls `rattle_simd_lib::v_mul_i64_checked`, which is itself implemented with eight scalar `overflowing_mul`s. Each lane product `prods[k]` is passed into `step_reduce_prod`, which binds it (`let _simd_prod = prod; let _simd_mul_ovf = mul_o;`) and discards it, returning the scalar `step_reduce_row` result. The SIMD lane products are **not** accumulated into the accumulator or overflow flag. Versions that accumulated the SIMD product directly did not discharge `rattle theorem`'s tactic, so the verified candidate keeps this scalar fallback. It passes `rattle theorem` + `rattle verdict -O3` + op=1 oracle parity, but it should not be read as a SIMD-product-consuming AVX-512 reduction. Both SIMD loops also guard the chunk call with an `if i % 8 == 0` branch (8 scalar steps in the else branch) so the locked `loop-i` invariant does not need an alignment conjunct.
- **1M-row comparison:** in the committed live run (`results/`), at `n=1_000_000` the Clang `-O3 -march=native` `unrolled_4x_branchless_v3` baseline beats the best verified Rattle candidate on **both** specs: filtered_affine_v1 1,435.009 µs vs `tiled_l2_small` 6,751.771 µs; masked_reduction_v1 1,759.815 µs vs `shift_add_strength_reduced` 3,601.683 µs (p50, in-process `op=2` loop).
