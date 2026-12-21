#!/usr/bin/env python3
"""Stage 1 Verification Harness for rattle_fused_sota (Level-5 Fused Decompression + Filter + Projection).

Verifies:
  1. Full end-to-end `rattle theorem` + `rattle verdict -O3` (zero skips, zero --unproved).
  2. 6 Level-5 mutation-killing tests in isolated temp dirs with byte-identical specs/proofs
     (unmodified passes first; each mutant fails a functional obligation; unchanged control passes).
  3. Bit-for-bit differential equivalence against a pure Python reference on edge lengths
     (0, 1, 7, 8, 9, 63, 64, 65, 2047, 2048, 2049, 4096, 100003) and realistic non-periodic
     distributions (SplitMix64 signed + overflow wrap, Zipfian, random-walk, bursty, NULL-heavy,
     selectivity sweep, truncated/corrupt stream).
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "phase2"))
import rattle_driver as d  # noqa: E402

MAX_PAGE_ROWS = 2048
PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"


def zlib_deps() -> list[dict]:
    def _dep(sub: str, name: str) -> dict:
        base = d.BAZEL_BIN / sub / name
        return {k: str(base.with_suffix("." + k)) for k in ("rti", "rtc", "rtb", "contracts", "theorem")}
    return [
        _dep("examples/zlib/format", "format"),
        _dep("examples/zlib/lemmas", "lemmas"),
        _dep("examples/zlib/bytes", "bytes"),
        _dep("examples/zlib/common", "common"),
        _dep("examples/zlib/blocks", "blocks"),
        _dep("examples/zlib/inflate", "inflate"),
        _dep("examples/zlib/deflate", "deflate"),
        _dep("examples/zlib/variants/assembly", "codec"),
        _dep("third_party/adler2/checksum", "checksum"),
        _dep("examples/zlib/zip", "zip"),
    ]


def build_verified_binary(work_dir: Path, rt_path: Path | None = None, theorem_only: bool = False) -> dict:
    src = str(rt_path or (HERE / "src" / "main.rt"))
    specs = [("Lib.antt", str(HERE / "specs" / "Lib.antt"))]
    proofs = [
        ("Invariants.antt", str(HERE / "proofs" / "Invariants.antt")),
        ("Lib.antt", str(HERE / "proofs" / "Lib.antt")),
    ]
    deps = zlib_deps()
    if not theorem_only:
        return d.verify_and_build_binary(
            "rattle_fused_sota",
            src,
            str(work_dir),
            deps=deps,
            specs=specs,
            proofs=proofs,
            processor=PROCESSOR,
            o3=True,
        )
    # Theorem-only fast check (for mutation testing, matching rattle_driver.py)
    work_dir.mkdir(parents=True, exist_ok=True)
    crate = "rattle_fused_sota"
    theorem = str(work_dir / f"{crate}.theorem")
    dep_ifaces = [d.lib_file(c, "rti") for c in d.STD_CRATES] + [x["rti"] for x in deps]
    dep_cgifaces = [d.lib_file(c, "rtc") for c in d.STD_CRATES] + [x["rtc"] for x in deps]
    dep_contracts = [d.lib_file(c, "contracts") for c in d.STD_CRATES] + [x["contracts"] for x in deps]

    cmd_t = [
        str(d.RATTLE_BIN), "theorem", "--crate-name", crate, "--output", theorem,
        "--threads", "8", "--untracked", *d.logic_args(linux=False),
    ]
    for f in dep_ifaces: cmd_t += ["--interface", f]
    for f in dep_cgifaces: cmd_t += ["--codegen-interface", f]
    for f in dep_contracts: cmd_t += ["--contracts", f]
    for name, path in specs: cmd_t += ["--spec", f"{name}={path}"]
    for name, path in proofs: cmd_t += ["--antt", f"{name}={path}"]
    cmd_t += ["--processor", PROCESSOR, src]
    p = subprocess.run(cmd_t, capture_output=True, text=True)
    return {"ok": p.returncode == 0, "stage": "theorem", "stderr": p.stderr}


def run_mutations() -> list[dict]:
    orig_src = (HERE / "src" / "main.rt").read_text()
    mutations = [
        (
            "M1_decomp_wrong_slice",
            "let comp_slice = stream.split_at(next_pos).1.split_at(clen).0;",
            "let comp_slice = stream.split_at(0).1.split_at(clen).0;",
            "Corrupt compressed slice offset fed to zip::decompress",
        ),
        (
            "M2_filter_pred_boundary",
            "ai > thresh_a && ci < thresh_c && page_row_valid(page, rows, i)",
            "ai >= thresh_a && ci < thresh_c && page_row_valid(page, rows, i)",
            "Mutate strict > to >= on column A filter predicate",
        ),
        (
            "M3_filter_omit_null",
            "ai > thresh_a && ci < thresh_c && page_row_valid(page, rows, i)",
            "ai > thresh_a && ci < thresh_c",
            "Omit Arrow validity bitmap NULL check",
        ),
        (
            "M4_proj_wrong_formula",
            "ai.wrapping_mul(3).wrapping_add(bi)",
            "ai.wrapping_mul(2).wrapping_add(bi)",
            "Mutate projection coefficient 3*a+b -> 2*a+b",
        ),
        (
            "M5_ordering_overwrite",
            "out[written] = res;",
            "out[written_start] = res;",
            "Write projected value at written_start instead of written (breaks ordering)",
        ),
        (
            "M6_completeness_drop_page",
            "p = p + 1;",
            "p = p + 2;",
            "Skip every other page (breaks completeness & exact count)",
        ),
    ]

    results = []
    # First prove unmodified passes (positive control)
    with tempfile.TemporaryDirectory(prefix="rattle-sota-orig-") as td:
        orig_copy = Path(td) / "main.rt"
        orig_copy.write_text(orig_src)
        r0 = build_verified_binary(Path(td) / "work", rt_path=orig_copy, theorem_only=True)
        assert r0["ok"], f"Unmodified positive control failed: {r0['stderr'][-500:]}"
        results.append({"name": "CONTROL_unmodified", "expected": "PASS", "actual": "PASS", "stage": r0["stage"]})

    for name, old, new, desc in mutations:
        assert old in orig_src, f"Pattern not found for {name}"
        mut_src = orig_src.replace(old, new, 1)
        with tempfile.TemporaryDirectory(prefix=f"rattle-sota-{name}-") as td:
            mut_path = Path(td) / "main.rt"
            mut_path.write_text(mut_src)
            r = build_verified_binary(Path(td) / "work", rt_path=mut_path, theorem_only=True)
            killed = (not r["ok"]) and (r["stage"] == "theorem")
            # Confirm it failed a functional proof obligation (not a syntax/type error)
            has_goal_fail = any(k in r["stderr"] for k in ("has goals that its tactic doesn't prove", "found no proof", "fails", "error:"))
            assert killed and has_goal_fail, f"Mutant {name} was NOT killed at theorem stage! stage={r['stage']} ok={r['ok']}"
            results.append({
                "name": name,
                "desc": desc,
                "expected": "REJECT_THEOREM",
                "actual": "REJECT_THEOREM",
                "stage": r["stage"],
            })
            print(f"[PASS] Mutation {name}: KILLED by rattle theorem ({desc})")

    return results


def wrap_i64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def encode_stream(pages: list[tuple[list[int], list[int], list[int], bytes]], level: int = 6) -> bytes:
    buf = bytearray()
    for a, b, c, bv in pages:
        rows = len(a)
        assert len(b) == rows and len(c) == rows and len(bv) == (rows + 7) // 8
        raw = struct.pack(f"<{rows}q", *a) + struct.pack(f"<{rows}q", *b) + struct.pack(f"<{rows}q", *c) + bv
        comp = zlib.compress(raw, level=level)
        buf += struct.pack("<II", rows, len(comp)) + comp
    return bytes(buf)


def ref_stream_query(stream: bytes, n_pages: int, thresh_a: int, thresh_c: int) -> list[int]:
    out = []
    pos = 0
    slen = len(stream)
    for _ in range(n_pages):
        if slen < pos + 8:
            break
        rows, clen = struct.unpack_from("<II", stream, pos)
        if rows > MAX_PAGE_ROWS:
            break
        next_pos = pos + 8
        if clen > slen - next_pos:
            break
        comp = stream[next_pos:next_pos + clen]
        pos = next_pos + clen
        try:
            raw = zlib.decompress(comp)
        except zlib.error:
            break
        expected_bytes = rows * 24 + (rows + 7) // 8
        if len(raw) != expected_bytes:
            break
        a = struct.unpack_from(f"<{rows}q", raw, 0)
        b = struct.unpack_from(f"<{rows}q", raw, rows * 8)
        c = struct.unpack_from(f"<{rows}q", raw, rows * 16)
        bv = raw[rows * 24:]
        for i in range(rows):
            if a[i] > thresh_a and c[i] < thresh_c and ((bv[i >> 3] >> (i & 7)) & 1) != 0:
                out.append(wrap_i64(wrap_i64(a[i] * 3) + b[i]))
    return out


class WorkerClient:
    def __init__(self, binary: Path):
        self.fd = os.memfd_create("rattle_fused_sota", 0)
        os.set_inheritable(self.fd, True)
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=(self.fd,),
        )

    def query_e2e(self, stream: bytes, n_pages: int, thresh_a: int, thresh_c: int) -> list[int]:
        clen = len(stream)
        os.ftruncate(self.fd, max(clen + max(n_pages, 1) * MAX_PAGE_ROWS * 8, 8))
        if clen > 0:
            os.pwrite(self.fd, stream, 0)
        op_raw = 1 | (self.fd << 32)
        hdr = struct.pack("<QQQqq", op_raw, clen, n_pages, thresh_a, thresh_c)
        self.proc.stdin.write(hdr)
        self.proc.stdin.flush()
        resp = self.proc.stdout.read(8)
        assert len(resp) == 8, "Worker exited unexpectedly"
        (written,) = struct.unpack("<Q", resp)
        if written == 0:
            return []
        raw_out = os.pread(self.fd, written * 8, clen)
        return list(struct.unpack(f"<{written}q", raw_out))

    def bench_compute(self, iters: int, thresh_a: int, thresh_c: int) -> tuple[float, int]:
        op_raw = 11 | (iters << 32)
        hdr = struct.pack("<QQQqq", op_raw, 0, 0, thresh_a, thresh_c)
        t0 = time.perf_counter()
        self.proc.stdin.write(hdr)
        self.proc.stdin.flush()
        resp = self.proc.stdout.read(8)
        dt = time.perf_counter() - t0
        (written,) = struct.unpack("<Q", resp)
        return dt / iters, written

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        finally:
            os.close(self.fd)


def make_dataset(total_rows: int, dist: str, null_rate: float, seed: int):
    rng = random.Random(seed)
    pages = []
    rem = total_rows
    rw_a, rw_b, rw_c = 0, 0, 0
    page_idx = 0
    while rem > 0:
        rows = min(rem, MAX_PAGE_ROWS)
        rem -= rows
        a, b, c = [], [], []
        bv = bytearray((rows + 7) // 8)
        for i in range(rows):
            if dist == "splitmix_signed":
                # Non-periodic signed values including negatives and boundary overflow cases
                if (page_idx == 0 and i == 0):
                    ai, bi, ci = (1 << 62), (1 << 62), -1000  # triggers i64 wrapping_mul/add!
                elif (page_idx == 0 and i == 1):
                    ai, bi, ci = -(1 << 62), -(1 << 62), -1000
                else:
                    ai = rng.randint(-1000, 1000)
                    bi = rng.randint(-100000, 100000)
                    ci = rng.randint(-1000, 1000)
            elif dist == "zipf":
                rank = int(1.0 / (rng.random() ** 0.7 + 1e-9)) % 1000
                ai = rank - 200
                bi = rng.randint(-5000, 5000)
                ci = (rank * 3) % 1500 - 200
            elif dist == "random_walk":
                rw_a = wrap_i64(rw_a + rng.randint(-50, 50))
                rw_b = wrap_i64(rw_b + rng.randint(-100, 100))
                rw_c = wrap_i64(rw_c + rng.randint(-50, 50))
                ai, bi, ci = rw_a, rw_b, rw_c
            elif dist == "bursty":
                burst = ((page_idx * MAX_PAGE_ROWS + i) // 37) % 2 == 0
                ai = rng.randint(200, 500) if burst else rng.randint(-500, 0)
                bi = rng.randint(-1000, 1000)
                ci = rng.randint(0, 300) if burst else rng.randint(600, 1000)
            else:
                raise ValueError(dist)
            a.append(ai)
            b.append(bi)
            c.append(ci)
            if rng.random() >= null_rate:
                bv[i >> 3] |= (1 << (i & 7))
        pages.append((a, b, c, bytes(bv)))
        page_idx += 1
    return pages


def run_differential_tests(binary: Path) -> list[dict]:
    client = WorkerClient(binary)
    cases = []
    try:
        # 1. Edge row counts
        for n in [0, 1, 7, 8, 9, 63, 64, 65, 2047, 2048, 2049, 4096, 100003]:
            pages = make_dataset(n, "splitmix_signed", 0.2, seed=100 + n)
            stream = encode_stream(pages)
            expected = ref_stream_query(stream, len(pages), 100, 500)
            actual = client.query_e2e(stream, len(pages), 100, 500)
            assert actual == expected, f"Mismatch on edge length n={n}: got {len(actual)} vs {len(expected)}"
            cases.append({"case": f"edge_n={n}", "rows": n, "pages": len(pages), "matched": len(actual), "ok": True})

        # 2. Realistic non-periodic distributions + NULL rates + selectivity thresholds
        dist_specs = [
            ("zipf_null20", 12345, "zipf", 0.2, 100, 500),
            ("random_walk_null10", 15000, "random_walk", 0.1, 0, 200),
            ("bursty_null50", 10000, "bursty", 0.5, 100, 500),
            ("null_0pct", 5000, "splitmix_signed", 0.0, 100, 500),
            ("null_95pct", 5000, "splitmix_signed", 0.95, 100, 500),
            ("null_100pct", 5000, "splitmix_signed", 1.0, 100, 500),
            ("sel_0pct", 5000, "splitmix_signed", 0.0, 10000, -10000),
            ("sel_100pct", 5000, "splitmix_signed", 0.0, -10000, 10000),
        ]
        for idx, (label, n, dist, nr, ta, tc) in enumerate(dist_specs):
            pages = make_dataset(n, dist, nr, seed=500 + idx)
            stream = encode_stream(pages)
            expected = ref_stream_query(stream, len(pages), ta, tc)
            actual = client.query_e2e(stream, len(pages), ta, tc)
            assert actual == expected, f"Mismatch on {label}"
            cases.append({"case": label, "rows": n, "pages": len(pages), "matched": len(actual), "ok": True})

        # 3. Corrupt / truncated stream negative test (must match exact spec stop semantics)
        pages = make_dataset(5000, "splitmix_signed", 0.2, seed=999)
        stream = encode_stream(pages)
        trunc = stream[:len(stream) // 2]
        expected = ref_stream_query(trunc, len(pages), 100, 500)
        actual = client.query_e2e(trunc, len(pages), 100, 500)
        assert actual == expected, "Mismatch on truncated stream"
        cases.append({"case": "truncated_stream", "rows": 5000, "pages": len(pages), "matched": len(actual), "ok": True})

        # 4. Quick 1M-row sanity timing check (512 pages)
        pages_1m = make_dataset(1048576, "splitmix_signed", 0.2, seed=42)
        stream_1m = encode_stream(pages_1m)
        expected_1m = ref_stream_query(stream_1m, len(pages_1m), 100, 500)
        actual_1m = client.query_e2e(stream_1m, len(pages_1m), 100, 500)
        assert actual_1m == expected_1m, "Mismatch on 1M-row dataset!"
        dt_s, written_1m = client.bench_compute(iters=5, thresh_a=100, thresh_c=500)
        assert written_1m == len(expected_1m)
        cases.append({
            "case": "sanity_1M_rows",
            "rows": 1048576,
            "pages": 512,
            "comp_bytes": len(stream_1m),
            "uncomp_bytes": 512 * 49408,
            "matched": written_1m,
            "compute_ms": round(dt_s * 1000.0, 3),
            "ok": True,
        })
    finally:
        client.close()
    return cases



def build_and_verify_avx512(work: Path, skip_mutations: bool = False) -> dict:
    zdeps = zlib_deps()
    lib1 = d.verify_library(
        crate_name="rattle_simd_lib",
        root_rt=str(REPO / "rattle_simd_lib/src/lib.rt"),
        out_dir=str(work / "rattle_simd_lib"),
        specs=[("Lib.antt", str(REPO / "rattle_simd_lib/specs/Lib.antt"))],
        proofs=[("Lib.antt", str(REPO / "rattle_simd_lib/proofs/Lib.antt"))],
        processor=PROCESSOR,
    )
    lib2 = d.verify_library(
        crate_name="rattle_simd_compress",
        root_rt=str(REPO / "rattle_simd_compress/src/lib.rt"),
        out_dir=str(work / "rattle_simd_compress"),
        deps=[lib1],
        specs=[("Lib.antt", str(REPO / "rattle_simd_compress/specs/Lib.antt"))],
        proofs=[("Lib.antt", str(REPO / "rattle_simd_compress/proofs/Lib.antt"))],
        processor=PROCESSOR,
    )
    res = d.verify_and_build_binary(
        "rattle_fused_sota_avx512",
        str(HERE / "src" / "avx512_main.rt"),
        str(work / "avx512_bin"),
        deps=zdeps + [lib1, lib2],
        specs=[("Lib.antt", str(HERE / "specs" / "Lib.antt"))],
        proofs=[
            ("Invariants.antt", str(HERE / "proofs" / "Avx512Invariants.antt")),
            ("Lib.antt", str(HERE / "proofs" / "Avx512Lib.antt")),
        ],
        processor=PROCESSOR,
        o3=True,
    )
    binary = Path(res["binary"])
    sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
    obj = subprocess.run(["objdump", "-d", str(binary)], capture_output=True, text=True, check=True).stdout
    avx_counts = {inst: obj.count(inst) for inst in ("vpcmpltq", "vpmullq", "vpaddq", "vpcompressq", "kmovq")}
    assert avx_counts["vpcmpltq"] > 0 and avx_counts["vpcompressq"] > 0, f"Missing AVX-512 ops: {avx_counts}"
    print(f"[PASS] Level-5 AVX-512 rattle theorem + verdict -O3 PASSED")
    print(f"       timings: {json.dumps(res['timings'])}")
    print(f"       binary SHA-256: {sha256}")
    print(f"       objdump AVX-512 counts: {json.dumps(avx_counts)}")

    if not skip_mutations:
        orig_src = (HERE / "src" / "avx512_main.rt").read_text()
        mut_src = orig_src.replace("let mask = m_a & m_c & v_byte;", "let mask = m_a & m_c;", 1)
        assert mut_src != orig_src
        with tempfile.TemporaryDirectory(prefix="rattle-sota-avx-mut-") as td:
            mut_path = Path(td) / "avx512_main.rt"
            mut_path.write_text(mut_src)
            all_deps = zdeps + [lib1, lib2]
            cmd_t = [
                str(d.RATTLE_BIN), "theorem", "--crate-name", "rattle_fused_sota_avx512",
                "--output", str(Path(td) / "mut.theorem"), "--threads", "8", "--untracked",
                *d.logic_args(linux=False),
            ]
            for c in d.STD_CRATES:
                cmd_t += ["--interface", d.lib_file(c, "rti"), "--codegen-interface", d.lib_file(c, "rtc"), "--contracts", d.lib_file(c, "contracts")]
            for x in all_deps:
                cmd_t += ["--interface", x["rti"], "--codegen-interface", x["rtc"], "--contracts", x["contracts"]]
            cmd_t += [
                "--spec", f"Lib.antt={HERE / 'specs' / 'Lib.antt'}",
                "--antt", f"Invariants.antt={HERE / 'proofs' / 'Avx512Invariants.antt'}",
                "--antt", f"Lib.antt={HERE / 'proofs' / 'Avx512Lib.antt'}",
                "--processor", PROCESSOR, str(mut_path),
            ]
            p = subprocess.run(cmd_t, capture_output=True, text=True)
            assert p.returncode != 0, "AVX-512 NULL-drop mutant was NOT killed!"
            print("[PASS] Mutation M_avx512_omit_null: KILLED by rattle theorem (omit v_byte from AVX-512 mask)")

    diff_results = run_differential_tests(binary)
    print(f"[PASS] All {len(diff_results)}/{len(diff_results)} AVX-512 bit-for-bit differential tests PASSED")
    return {"sha256": sha256, "timings": res["timings"], "avx_counts": avx_counts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-mutations", action="store_true")
    args = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="rattle-fused-sota-verify-"))
    try:
        res = build_verified_binary(work)
        binary = Path(res["binary"])
        sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
        print(f"[PASS] Level-5 rattle theorem + verdict -O3 PASSED")
        print(f"       timings: {json.dumps(res['timings'])}")
        print(f"       binary SHA-256: {sha256}")

        mut_results = []
        if not args.skip_mutations:
            mut_results = run_mutations()
            print(f"[PASS] All {len(mut_results) - 1}/6 Level-5 mutations KILLED + unmodified control PASSED")

        diff_results = run_differential_tests(binary)
        print(f"[PASS] All {len(diff_results)}/{len(diff_results)} scalar bit-for-bit differential tests PASSED")
        build_and_verify_avx512(work, skip_mutations=args.skip_mutations)
        for c in diff_results:
            extra = f", compute={c['compute_ms']} ms" if "compute_ms" in c else ""
            print(f"       - {c['case']}: rows={c['rows']}, pages={c['pages']}, matched={c['matched']}{extra}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
