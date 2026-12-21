# Equivalent competitive baselines

All baselines implement the same Track 6 semantics (`common.py`):

- Category A/B: `WHERE a>100 AND c<500 AND b_valid` → `wrap64(a*3+b)` plus exact reductions
- Category C: `WHERE (a as u64)%10000 < sel AND b_valid` → `CASE WHEN a>0 THEN wrap64(a*3+b) ELSE wrap64(a-c32)`

| Baseline | How it is built | Notes |
|---|---|---|
| Hand-optimized C | `gcc` and `clang` `-O3 -march=native` (`trillion_engine_*`) | Same kernels as the Track 6 engine |
| Hand-optimized C++20 | `g++ -std=c++20 -O3 -march=native` (`cpp_mt`) | `std::thread`; clang++ skipped on this VM (missing `<cinttypes>`/libc++) |
| Optimized Rust | `rustc -C opt-level=3 -C target-cpu=native` | Independent scalar reimplementation |
| DuckDB / Polars / PyArrow | pip-installed; chunked Arrow/DataFrame scans | Generation is Python/numpy; wrap64 kept exact in numpy |
| Spark | `spark_runner.py` | **PENDING_HOST_SPARK** if `pyspark` is not installed |
