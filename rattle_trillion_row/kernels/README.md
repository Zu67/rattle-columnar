# Track 6 verified kernels vs unverified orchestration

Live 8-core Xeon AVX-512 box run (commit `70c8aa2` plus follow-up spec-lock
coverage). Both crates returned **`VERDICT_OK`** from `rattle theorem` +
`rattle verdict -O3 --processor x86-64-v4+vbmi2+vnni+vpopcntdq`.

| Artifact | Theorem | Verdict -O3 | Total | Record |
|---|---:|---:|---:|---|
| `kernels/` | 4.410 s | 3.915 s | 8.353 s | `results/rattle_verify.json` (binary SHA-256 `f91c8f4a…ef4c1`) |
| `kernels_worker/` | 6.892 s | 11.584 s | 18.660 s | `results/rattle_verify_worker.json` (binary SHA-256 `3653d14a…c89ef`) |

Re-run on a host with `RATTLE_BIN` set:

```bash
python3 rattle_trillion_row/verify_on_host.py            # kernels/
python3 rattle_trillion_row/host/verify_worker_build.py  # kernels_worker/
```

If `rattle` is absent on a given machine, `verify_on_host.py` still writes the
SHA-256 spec lock and prints `PENDING_HOST_RATTLE_VERDICT` rather than inventing
a verdict. That is a **machine-local** probe result, not the Track 6 box
status: the box already produced `VERDICT_OK` (see
`rattle_trillion_row/TRILLION_ROW_REPORT.md` §3).

## Verified (per-tile / per-partition kernels)

| Artifact | What is proved |
|---|---|
| `main.rt` `pred_byte_ref` / `avx512_pred_tile` / `avx2_pred_tile` | Signed predicate tile `(a>100) && (c<500) && b_valid` bit-for-bit vs `IsPredTile` |
| `fused_scalar_i64` / `fused_avx2_i64` / `fused_avx512_i64` / `fused_dispatch_i64` | Level-5 equality to `fused_expected` (compacted `wrap64(a*3+b)` stream) |
| `specs/Lib.antt` | Immutable spec: `fused_expected`, `IsPredTile` |
| `proofs/*.antt` | AnTT proofs (AVX-512 `vpcmpltq`, AVX2 `vpcmpgtq`) |
| `spec_lock.sha256` | SHA-256 lock of every `.rt` / `.antt` |

`kernels_worker/` keeps the same crate name `trillion_kernels`, **byte-identical**
`specs/` + `proofs/` (locked in `kernels_worker/spec_lock.sha256`), and
**byte-identical proved kernel function bodies** extracted from `main.rt`.
Pytest (`tests/test_spec_lock.py`) checks that a tamper to those specs, proofs,
or proved kernels fails the lock. The worker only drops crate-level
`#![never_panics]` and appends an unverified driver so the verdict binary can
be timed over Track 6 data.

C/Rust/C++ tile kernels implement the same `fused_expected` predicate and
wrapping projection. Empirical bit-exact aggregate parity is in
`rattle_trillion_row/tests/`.

## Unverified (orchestration)

Deliberately **outside** the AnTT contracts and **not** claimed as proved:

- pthread / `std::thread` / Python process pool
- range partitioning `[start, end)`
- `pthread_setaffinity_np` / NUMA first-touch
- associative reduction merge (`count`, `sum_i128`, `min`, `max`, XOR digest)
- SplitMix64 generation and Category A repeated-tile driver
- `kernels_worker/main.rt` driver: CLI, FIFO loop, scalar post-kernel re-check
  + accumulator fold (`w_chunk_ab`), scalar Category C loop
- this directory's C AVX-512 fused-reduce inner loop (no materialization)

The C fused-reduce path is **empirically** matched to the Python oracle
(aggregates + digest) but is not `rattle verdict` machine code.
