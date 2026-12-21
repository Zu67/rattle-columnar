"""Optional `perf stat` counters with graceful fallback."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


EVENTS = "cycles,instructions,branches,branch-misses,cache-misses,LLC-loads,LLC-load-misses"

_PERF_PROBE: tuple[bool, str] | None = None


def perf_available() -> tuple[bool, str]:
    global _PERF_PROBE
    if _PERF_PROBE is not None:
        return _PERF_PROBE
    if not shutil.which("perf"):
        _PERF_PROBE = (False, "perf binary not on PATH")
        return _PERF_PROBE
    try:
        paranoid = Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip()
    except OSError:
        paranoid = "unknown"
    try:
        p = subprocess.run(
            ["perf", "stat", "-e", "cycles", "--", "true"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if p.returncode != 0:
            _PERF_PROBE = (False, f"perf_event_paranoid={paranoid}: {p.stderr.strip()[:200]}")
            return _PERF_PROBE
    except Exception as e:  # noqa: BLE001
        _PERF_PROBE = (False, f"perf probe failed: {e}")
        return _PERF_PROBE
    _PERF_PROBE = (True, f"ok (perf_event_paranoid={paranoid})")
    return _PERF_PROBE


def wrap_perf(cmd: list[str]) -> tuple[list[str], Path | None]:
    ok, _ = perf_available()
    if not ok:
        return cmd, None
    errfile = Path("/tmp") / f"rnb_perf_{os.getpid()}.txt"
    return ["perf", "stat", "-x,", "-e", EVENTS, "-o", str(errfile), "--", *cmd], errfile


def parse_perf(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    out = {}
    try:
        for line in path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 3:
                continue
            val, _, name = parts[0], parts[1], parts[2]
            try:
                out[name] = float(val) if val not in {"<not counted>", "<not supported>"} else None
            except ValueError:
                out[name] = None
        if "cycles" in out and "instructions" in out and out["cycles"] and out["instructions"]:
            out["ipc"] = out["instructions"] / out["cycles"]
    except OSError:
        return None
    return out or None
