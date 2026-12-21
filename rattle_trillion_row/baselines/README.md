# Equivalent competitive baselines

All baselines implement the same Track 6 semantics (`common.py`):

- Category A/B: `WHERE a>100 AND c<500 AND b_valid` → `wrap64(a*3+b)` plus exact reductions
- Category C: `WHERE (a as u64)%10000 < sel AND b_valid` → `CASE WHEN a>0 THEN wrap64(a*3+b) ELSE wrap64(a-c32)`

Live 8-core Xeon AVX-512 box measurements (not the 4-vCPU cloud VM):
`results/box_suite_native_rattle.json`, `results/box_libs_spark.json`,
`results/box_libs_duckdb_polars_pyarrow.json`.

| Baseline | How it is built | Notes |
|---|---|---|
| Hand-optimized C | `gcc` and `clang` `-O3 -march=native` (`trillion_engine_*`) | Same kernels as the Track 6 engine; fused filter+project+aggregate |
| Hand-optimized C++20 | `clang++ -std=c++20 -O3 -march=native` (`cpp_mt`) on the box (`g++` absent there; this VM may use `g++`) | `std::thread` |
| Optimized **scalar** Rust | `rustc -C opt-level=3 -C target-cpu=native` | Safe-Rust scalar inner loop; **no explicit AVX-512/AVX2 intrinsics** |
| DuckDB / Polars / PyArrow | pip-installed; chunked Arrow/DataFrame scans | Category A **regenerates** columns per chunk (`i % tile`); Category B is the apples-to-apples unique-stream comparison |
| Spark | `spark_runner.py` / `host/run_box_libs.py spark` | **Measured** on the box as PySpark 4.0.1 `local[8]` (`results/box_libs_spark.json`). Prints `PENDING_HOST_SPARK` only if `pyspark` is absent on the machine running the runner. Same Category A per-chunk generation caveat as DuckDB/Polars/PyArrow |
