#!/usr/bin/env python3
"""Hardware capability characterization for Track 6.

Writes rattle_trillion_row/results/hardware_profile.json.
Compiles and runs STREAM + sequential storage benches (real measurements).
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BUILD = ROOT / "build"


def read_text(p: str | Path) -> str | None:
    try:
        return Path(p).read_text()
    except OSError:
        return None


def cpu_flags() -> list[str]:
    info = read_text("/proc/cpuinfo") or ""
    for line in info.splitlines():
        if line.lower().startswith("flags"):
            return line.split(":", 1)[1].split()
    return []


def simd_from_flags(flags: list[str]) -> dict:
    keys = [
        "avx", "avx2", "avx512f", "avx512dq", "avx512cd", "avx512bw", "avx512vl",
        "avx512_vbmi", "avx512_vbmi2", "avx512_vnni", "avx512_bitalg", "avx512_vpopcntdq",
        "avx512_bf16", "avx512_fp16", "avx512ifma", "avx_vnni", "bmi1", "bmi2", "popcnt",
        "fma", "sse4_2",
    ]
    s = set(flags)
    return {k: (k in s) for k in keys}


def cache_hierarchy() -> list[dict]:
    out = []
    base = Path("/sys/devices/system/cpu/cpu0/cache")
    if not base.exists():
        return out
    for d in sorted(base.glob("index*")):
        def g(name):
            t = read_text(d / name)
            return t.strip() if t else None
        out.append({
            "index": d.name,
            "level": g("level"),
            "type": g("type"),
            "size": g("size"),
            "ways": g("ways_of_associativity"),
            "coherency_line_size": g("coherency_line_size"),
            "number_of_sets": g("number_of_sets"),
            "shared_cpu_list": g("shared_cpu_list"),
        })
    return out


def cgroup_cpu() -> dict:
    cg = None
    t = read_text("/proc/self/cgroup")
    if t:
        for line in t.splitlines():
            if line.startswith("0::"):
                cg = line.split(":", 2)[-1]
    paths = []
    if cg:
        paths.append(Path("/sys/fs/cgroup") / cg.lstrip("/"))
        paths.append(Path("/sys/fs/cgroup") / cg.lstrip("/").rsplit("/", 1)[0])
    info = {"cgroup": cg, "cpu.max": None, "cpu.cfs_quota_us": None, "cpu.cfs_period_us": None,
            "cpuset.cpus.effective": None, "memory.max": None, "quota_cpus": None, "quota_note": None}
    for p in paths:
        for name in ("cpu.max", "cpuset.cpus.effective", "memory.max"):
            v = read_text(p / name)
            if v and info.get(name) is None:
                info[name] = v.strip()
        v1 = read_text(p / "cpu.cfs_quota_us")
        v2 = read_text(p / "cpu.cfs_period_us")
        if v1:
            info["cpu.cfs_quota_us"] = v1.strip()
        if v2:
            info["cpu.cfs_period_us"] = v2.strip()
    # Interpret
    if info["cpu.max"]:
        parts = info["cpu.max"].split()
        if parts[0] == "max":
            info["quota_cpus"] = None
            info["quota_note"] = "cgroup v2 cpu.max=max (no CFS quota); bound is cpuset width"
        elif len(parts) == 2 and parts[1] != "0":
            info["quota_cpus"] = float(parts[0]) / float(parts[1])
            info["quota_note"] = f"cgroup v2 cpu.max quota {parts[0]}/{parts[1]} s"
    elif info["cpu.cfs_quota_us"] and info["cpu.cfs_quota_us"] not in ("-1", "max"):
        q = float(info["cpu.cfs_quota_us"])
        per = float(info["cpu.cfs_period_us"] or 100000)
        info["quota_cpus"] = q / per
        info["quota_note"] = "cgroup v1 cfs_quota"
    else:
        info["quota_note"] = "no CFS quota found; using online CPU count"
    return info


def numa() -> dict:
    nodes = []
    nd = Path("/sys/devices/system/node")
    if nd.exists():
        for n in sorted(nd.glob("node[0-9]*")):
            mem = read_text(n / "meminfo")
            cpulist = read_text(n / "cpulist")
            nodes.append({"node": n.name, "cpulist": (cpulist or "").strip(), "meminfo_head": (mem or "").splitlines()[:6]})
    return {
        "numactl": shutil.which("numactl"),
        "nodes": nodes,
        "numa_node_count": len(nodes),
    }


def lscpu() -> dict:
    p = subprocess.run(["lscpu"], capture_output=True, text=True)
    d = {}
    for line in (p.stdout or "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()
    return d


def meminfo() -> dict:
    out = {}
    t = read_text("/proc/meminfo") or ""
    for line in t.splitlines():
        k, v = line.split(":", 1)
        out[k] = v.strip()
    return {k: out[k] for k in ("MemTotal", "MemFree", "MemAvailable", "Cached", "Buffers", "SwapTotal") if k in out}


def ensure_benches() -> None:
    sys.path.insert(0, str(ROOT))
    from build import compile_all
    compile_all()


def run_json(cmd: list[str]) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"error": p.stderr[-2000:], "stdout": p.stdout[-2000:], "cmd": cmd}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"raw": p.stdout, "stderr": p.stderr}


def rattle_status() -> dict:
    env_bin = os.environ.get("RATTLE_BIN")
    which = shutil.which("rattle")
    root = os.environ.get("RATTLE_ROOT")
    candidates = [env_bin, which]
    if root:
        candidates.append(str(Path(root) / "build" / "rattle"))
    found = None
    for c in candidates:
        if c and Path(c).exists():
            found = c
            break
    return {
        "RATTLE_BIN_env": env_bin,
        "which_rattle": which,
        "RATTLE_ROOT": root,
        "found": found,
        "status": "AVAILABLE" if found else "PENDING_HOST_RATTLE_VERDICT",
    }


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    flags = cpu_flags()
    ls = lscpu()
    cg = cgroup_cpu()
    online = os.cpu_count() or 1
    physical = ls.get("Core(s) per socket")
    sockets = ls.get("Socket(s)")
    try:
        phys = int(physical or "0") * int(sockets or "1")
    except ValueError:
        phys = online

    profile = {
        "hostname": platform.node(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "cpu_model": ls.get("Model name") or (read_text("/proc/cpuinfo") or "").split("model name")[-1].split("\n")[0].split(":")[-1].strip(),
        "physical_cores_reported": phys,
        "logical_cores": int(ls.get("CPU(s)") or online),
        "online_cpus": online,
        "threads_per_core": ls.get("Thread(s) per core"),
        "sockets": sockets,
        "cpu_mhz": ls.get("CPU MHz") or ls.get("CPU(s) scaling MHz"),
        "hypervisor": ls.get("Hypervisor vendor"),
        "simd": simd_from_flags(flags),
        "flags": flags,
        "cache": cache_hierarchy(),
        "lscpu_cache": {k: ls[k] for k in ls if "cache" in k.lower() or k.startswith("L1") or k.startswith("L2") or k.startswith("L3")},
        "memory": meminfo(),
        "numa": numa(),
        "cgroup": cg,
        "rattle": rattle_status(),
        "compilers": {
            "gcc": subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[:1],
            "clang": subprocess.run(["clang", "--version"], capture_output=True, text=True).stdout.splitlines()[:1],
            "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip() if shutil.which("rustc") else None,
        },
    }

    print("Compiling benches...", flush=True)
    ensure_benches()
    n_stream = 12 * 1000 * 1000  # ~96 MiB * 3 arrays; exceeds L2, may still sit in 320 MiB L3
    # Use a larger STREAM if memory allows (~3 x 256 MiB)
    mem_kb = int(re.sub(r"[^0-9]", "", (meminfo().get("MemAvailable") or "0").split()[0]) or "0")
    if mem_kb > 4_000_000:
        n_stream = 40 * 1000 * 1000  # 320 MiB * 3 = 960 MiB, should exceed 320 MiB L3
    profile["stream"] = run_json([str(BUILD / "stream_bench"), str(n_stream), str(online)])
    profile["storage"] = run_json([str(BUILD / "storage_bench"), str(256 * 1024 * 1024)])
    profile["bottleneck_notes"] = [
        "STREAM triad is the DRAM bandwidth ceiling for unique streaming (Category B/C).",
        "Category A resident tiles are intended to be L2/L3 bound, not DRAM bound.",
        "If STREAM GB/s * does not scale 1→N, the VM is quota/sharing/bandwidth limited.",
        "cgroup cpu.max=max here means no CFS quota; the real cap is cpuset width (online vCPUs).",
        "L3 of hundreds of MiB (if reported) can hide STREAM sizes that would be DRAM-bound on smaller caches.",
    ]
    out = RESULTS / "hardware_profile.json"
    out.write_text(json.dumps(profile, indent=2) + "\n")
    print(f"wrote {out}")
    print(json.dumps({
        "cpu_model": profile["cpu_model"],
        "logical_cores": profile["logical_cores"],
        "online_cpus": profile["online_cpus"],
        "avx512f": profile["simd"].get("avx512f"),
        "avx512_vbmi2": profile["simd"].get("avx512_vbmi2"),
        "rattle": profile["rattle"]["status"],
        "stream_threads": profile["stream"].get("threads") if isinstance(profile["stream"], dict) else None,
        "storage": {k: profile["storage"].get(k) for k in ("read_gbs", "write_gbs", "o_direct") if isinstance(profile["storage"], dict)},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
