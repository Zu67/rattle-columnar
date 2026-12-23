#!/usr/bin/env python3
"""One-command Track 6 demo: hardware probe, correctness, fast scaling showcase.

    python3 rattle_trillion_row/demo.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def banner(msg: str) -> None:
    print("\n" + "=" * 72)
    print(msg)
    print("=" * 72, flush=True)


def main() -> int:
    banner("1/4 Hardware probe")
    subprocess.check_call([sys.executable, str(ROOT / "hw_probe.py")])

    banner("2/4 Spec lock + Rattle binary status (honest)")
    subprocess.check_call([sys.executable, str(ROOT / "verify_on_host.py")])

    banner("3/4 Correctness vs Python oracle (tiny + 10M B) + negative controls")
    from common import reduce_range, reduce_range_drop_nulls, buggy_gap_partitions, split_range, assert_partitions_cover
    from native import run_engine
    from build import compile_all
    compile_all()

    n = 20_000
    ora = reduce_range(0, n, "B")
    eng = run_engine(cat="B", n=n, threads=4, isa="avx512")
    assert eng["digest"] == ora.as_dict()["digest"], (eng["digest"], ora.as_dict()["digest"])
    assert eng["count"] == ora.count
    print(f"OK 20k B  oracle==engine digest={eng['digest']} count={eng['count']}")

    n10 = 10_000_000
    ora10 = reduce_range(0, n10, "B")
    eng10 = run_engine(cat="B", n=n10, threads=4, isa="avx512")
    assert eng10["digest"] == ora10.as_dict()["digest"]
    print(f"OK 10M B oracle==engine digest={eng10['digest']} count={eng10['count']}")
    print(f"   SINK {eng10['volatile_sink']}  unique_rows={eng10['n_unique']} logical={eng10['n_logical']}")

    bad = reduce_range_drop_nulls(0, n)
    assert bad.count != ora.count
    print("OK negative control: dropped NULL mask diverges")
    try:
        assert_partitions_cover(buggy_gap_partitions(n, 4), n)
        raise SystemExit("negative control failed: gap not caught")
    except AssertionError:
        print("OK negative control: off-by-one partition gap caught")
        assert_partitions_cover(split_range(n, 4), n)

    banner("4/4 Fast scaling showcase (A/B/C at 10M and 100M, 1–4 threads)")
    from native import engine_bin
    binp = str(engine_bin())
    showcase = []
    for cat, nrun in (("A", 100_000_000), ("B", 10_000_000), ("C", 10_000_000)):
        for th in (1, 4):
            p = subprocess.run(
                [binp, "--cat", cat, "--n", str(nrun), "--threads", str(th), "--isa", "avx512", "--tile", "65536", "--sel", "1250"],
                capture_output=True, text=True, check=True,
            )
            d = json.loads(p.stdout)
            showcase.append(d)
            print(
                f"  cat={cat} n={nrun:<12} th={th}  {d['seconds']:.4f}s  "
                f"{d['logical_rows_per_sec']:.3e} rows/s  unique={d['n_unique']}  "
                f"digest={d['digest']}  sink={d['volatile_sink']}",
                flush=True,
            )
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "demo_showcase.json").write_text(json.dumps(showcase, indent=2) + "\n")
    print("\nDemo complete. Full ladder: python3 rattle_trillion_row/bench_trillion.py")
    print("Report: rattle_trillion_row/TRILLION_ROW_REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
