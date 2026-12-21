# Track 6 — The Trillion Row Challenge

Strictly additive experiment under this directory only. **Numbers in the report
are from the live 8-core Xeon AVX-512 box**, not the earlier 4-vCPU cloud VM.

- Report: [`TRILLION_ROW_REPORT.md`](TRILLION_ROW_REPORT.md)
- Demo: `python3 rattle_trillion_row/demo.py`
- Verified vs unverified boundary: [`kernels/README.md`](kernels/README.md)
- Box Rattle proofs: `results/rattle_verify.json` (`kernels/`, `VERDICT_OK`) and
  `results/rattle_verify_worker.json` (`kernels_worker/`, `VERDICT_OK`)
- Host re-verify: `python3 rattle_trillion_row/verify_on_host.py` and
  `python3 rattle_trillion_row/host/verify_worker_build.py`
- PySpark `local[8]` was measured on the box (`results/box_libs_spark.json`);
  `PENDING_HOST_SPARK` is only the fallback when `pyspark` is absent on a machine
