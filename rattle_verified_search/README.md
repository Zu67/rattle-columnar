# Track 4 — Verified Automatic Optimization Search

Bounded, deterministic prototype of an **immutable-spec, formally-gated superoptimizer** for the Rattle columnar kernels in this repository. All code in this directory is **additive**: it does not modify `rattle_simd_lib/`, `rattle_simd_compress/`, `rattle_simd_perf/`, or any other existing tree.

Generated Rattle follows this repo’s conventions: `#![never_panics]`, `#[total]` / `#[never_panics]`, `requires` / `ensures` with `length` / `take` / `≡`, Arrow LSB-first validity bitmaps, `overflowing_*` ANSI arithmetic, AnTT `loop-i` / `loop-i-measure` invariants, and `asm fn` + `machine_code` SIMD in the style of `rattle_simd_lib` (`vpcmpgtq` / `vpcmpltq`, `x86-64-v3` / `x86-64-v4+vbmi2+vnni+vpopcntdq`).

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
   AVX2 / AVX-512)
                                   │
                                   ▼
                    ┌──────────────────────────────────────┐
                    │  Verifier gate                       │
                    │  rattle theorem + rattle verdict -O3 │
                    │  OR dry-run-ci (SIMULATED_CI_ONLY)   │
                    │  AST + reference-C differential      │
                    │  never --unproved, never .so         │
                    └──────────────┬───────────────────────┘
                                   │ survivors only
                                   ▼
                    ┌──────────────────────────────────────┐
                    │  Bench: shuffled order, warmup,      │
                    │  p50/p95/mean/95% bootstrap CI,      │
                    │  GB/s, Mrows/s, VmHWM, SHA-256       │
                    │  bit-for-bit vs locked oracle        │
                    └──────────────┬───────────────────────┘
                                   ▼
                    Strategy cache ──► unseen-workload reuse
                    (winner + exe SHA-256 + feature signature)
```

## Security model (immutable-spec wall)

1. **Specs are locked.** `spec/spec_lock.json` pins SHA-256 of every spec `.rt`, AnTT postcondition file, loop-invariant template, verifier harness (Rattle + C), `contract.txt`, `acceptance.json`, and `metadata.py`.
2. **`verify_spec_integrity()` is mandatory** before verification and before benchmarking. Flipping one byte of a spec or harness raises `SpecIntegrityError` and the CLI exits non-zero.
3. **Generators never see spec source.** They receive frozen `SpecMetadata` (ids + numeric constants such as `a > 100`, `c < 500`, `* 3`). They cannot rewrite acceptance criteria or the verifier.
4. **Every candidate must embed the locked `requires` / `ensures` block verbatim.** Weakening `ensures { true }` is rejected by the AST/contract gate.
5. **Proof shortcuts are banned** from the benchmark pool: `axiom`, `admit`, `sorry`, `postulate`, `unsafe`, `trusted`, `--unproved`, `extern "C"` `.so` images. Only `rattle theorem` + `rattle verdict -O3` executables (or explicitly labeled `SIMULATED_CI_ONLY` dry-run binaries) may be timed or cached.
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
| `scalar_baseline` | naive loop |
| `unrolled_4x` | 4-wide unroll |
| `branchless_select` | predication / cmov-style |
| `shift_add_strength_reduced` | `3*x` → `(x+x)+x` |
| `tiled_l2_small` / `tiled_l2_large` | tiles 256 / 2048 |
| `fused_streaming` | one-pass filter+project |
| `unfused_materialized` | materialize predicate, then project |
| `simd_avx2` / `simd_avx512` | repo-style `asm fn` + C intrinsics |
| `neg_wrong_predicate` | `>=` vs `>` (or inverted flag) |
| `neg_off_by_one` | drops the last element |
| `neg_broken_null_or_overflow` | skips validity / wraps without a flag |

## CLI

```bash
# From the repository root.
export PYTHONPATH=.

# 1. SpecLock + acceptance oracle (must exit 0).
python3 -m rattle_verified_search verify-lock

# 2. Offline CI (this CloudAgent VM): AST + gcc -O3 differential + bench + cache + reuse.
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
git diff origin/main -- rattle_simd_lib/ rattle_simd_compress/ rattle_simd_perf/
# empty
```

## Live-box rattle notes

`rattle theorem` + `rattle verdict -O3 --processor x86-64-v4+vbmi2+vnni+vpopcntdq` is invoked as an external subprocess. The driver refuses `--unproved` and `.so` / `--image` in the argument list. Spec AnTT (`specs.antt`) and crate-specific `invariants.antt` (with `{{CRATE}}` substituted) are passed as `--spec` / `--antt`, matching `phase1/rattle_driver.py` and `rattle_simd_lib/verify_simd_lib.py`.

A full production worker I/O protocol (memfd columns) is out of scope for this prototype; the locked Rattle harness is a verdict self-test on the committed acceptance vectors (same pattern as `phase2/primitives/fused_verdict_check.rt`). Dry-run-ci is the path that exercises full random workloads, SHA-256 parity, cache, and reuse on machines without rattle.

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
