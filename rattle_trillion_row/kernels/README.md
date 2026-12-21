# Track 6 verified kernels vs unverified orchestration

## Verified (per-tile / per-partition kernels)

These Rattle sources are intended to be checked with `rattle theorem` and
`rattle verdict -O3 --processor x86-64-v4+vbmi2+vnni+vpopcntdq` on a host that
has the Rattle toolchain (`python3 rattle_trillion_row/verify_on_host.py`).

| Artifact | What is proved (when rattle is present) |
|---|---|
| `main.rt` `pred_byte_ref` / `avx512_pred_tile` / `avx2_pred_tile` | Signed predicate tile `(a>100) && (c<500) && b_valid` bit-for-bit vs `IsPredTile` |
| `fused_scalar_i64` / `fused_avx2_i64` / `fused_avx512_i64` / `fused_dispatch_i64` | Level-5 equality to `fused_expected` (compacted `wrap64(a*3+b)` stream) |
| `specs/Lib.antt` | Immutable spec: `fused_expected`, `IsPredTile` |
| `proofs/*.antt` | AnTT proofs (AVX-512 `vpcmpltq`, AVX2 `vpcmpgtq`) |
| `spec_lock.sha256` | SHA-256 lock of every `.rt` / `.antt` |

On this Cloud VM **`rattle` is not installed**. Proof status is therefore
`PENDING_HOST_RATTLE_VERDICT`. We do **not** invent theorem/verdict timings.

C/Rust/C++ tile kernels implement the same `fused_expected` predicate and
wrapping projection. Empirical bit-exact aggregate parity is in
`rattle_trillion_row/tests/`.

## Unverified (orchestration)

Deliberately **outside** the Rattle crate and **not** claimed as AnTT-proved:

- pthread / `std::thread` pool
- range partitioning `[start, end)`
- `pthread_setaffinity_np` / NUMA first-touch
- associative reduction merge (`count`, `sum_i128`, `min`, `max`, XOR digest)
- SplitMix64 generation and Category A repeated-tile driver
- this directory's C AVX-512 fused-reduce inner loop (no materialization)

The C fused-reduce path is **empirically** matched to the Python oracle
(aggregates + digest) but is not `rattle verdict` machine code.
