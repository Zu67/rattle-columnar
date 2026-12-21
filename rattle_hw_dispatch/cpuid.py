"""Python CPUID wrapper: native probe library/CLI, then /proc/cpuinfo fallback."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent

CPUID_FLAG_NAMES = (
    "sse4_2",
    "popcnt",
    "bmi2",
    "avx2",
    "avx512f",
    "avx512vl",
    "avx512bw",
    "avx512dq",
    "avx512_vbmi2",
)

PROC_FLAG_ALIASES = {
    "sse4_2": ("sse4_2",),
    "popcnt": ("popcnt",),
    "bmi2": ("bmi2",),
    "avx2": ("avx2",),
    "avx512f": ("avx512f",),
    "avx512vl": ("avx512vl",),
    "avx512bw": ("avx512bw",),
    "avx512dq": ("avx512dq",),
    "avx512_vbmi2": ("avx512_vbmi2", "avx512vbmi2"),
}


@dataclass(frozen=True)
class CpuProfile:
    arch: str
    vendor: str
    family: int
    model: int
    stepping: int
    flags: frozenset[str]
    l1d_kib: int = 0
    l2_kib: int = 0
    l3_kib: int = 0
    source: str = "unknown"
    os_avx: bool = False
    os_avx512: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def signature(self) -> str:
        flag_part = ",".join(sorted(self.flags))
        return (
            f"{self.arch}:{self.vendor}:f{self.family:x}m{self.model:x}s{self.stepping}"
            f":l1={self.l1d_kib}:l2={self.l2_kib}:l3={self.l3_kib}:{flag_part}"
        )

    def has(self, flag: str) -> bool:
        return flag in self.flags

    def has_all(self, flags: Iterable[str]) -> bool:
        return all(self.has(f) for f in flags)

    def to_json(self) -> dict:
        d = asdict(self)
        d["flags"] = sorted(self.flags)
        d["notes"] = list(self.notes)
        d["signature"] = self.signature
        return d


class _CpuFeatures(ctypes.Structure):
    _fields_ = [
        ("vendor", ctypes.c_char * 13),
        ("family", ctypes.c_uint),
        ("model", ctypes.c_uint),
        ("stepping", ctypes.c_uint),
        ("sse4_2", ctypes.c_int),
        ("popcnt", ctypes.c_int),
        ("bmi2", ctypes.c_int),
        ("avx2", ctypes.c_int),
        ("avx512f", ctypes.c_int),
        ("avx512vl", ctypes.c_int),
        ("avx512bw", ctypes.c_int),
        ("avx512dq", ctypes.c_int),
        ("avx512_vbmi2", ctypes.c_int),
        ("os_avx", ctypes.c_int),
        ("os_avx512", ctypes.c_int),
        ("l1d_kib", ctypes.c_uint),
        ("l2_kib", ctypes.c_uint),
        ("l3_kib", ctypes.c_uint),
    ]


def _lib_path() -> Path:
    return HERE / "libcpuid_probe.so"


def compile_probe(cc: str = "gcc") -> Path:
    src = HERE / "cpuid_probe.c"
    dest = _lib_path()
    cmd = [cc, "-O2", "-fPIC", "-shared", "-o", str(dest), str(src)]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return dest


def _from_native_struct(feat: _CpuFeatures, source: str) -> CpuProfile:
    flags = []
    mapping = [
        ("sse4_2", feat.sse4_2),
        ("popcnt", feat.popcnt),
        ("bmi2", feat.bmi2),
        ("avx2", feat.avx2),
        ("avx512f", feat.avx512f),
        ("avx512vl", feat.avx512vl),
        ("avx512bw", feat.avx512bw),
        ("avx512dq", feat.avx512dq),
        ("avx512_vbmi2", feat.avx512_vbmi2),
    ]
    for name, bit in mapping:
        if bit:
            flags.append(name)
    vendor = feat.vendor.decode("ascii", errors="replace").strip("\x00") or "unknown"
    return CpuProfile(
        arch="x86_64",
        vendor=vendor,
        family=int(feat.family),
        model=int(feat.model),
        stepping=int(feat.stepping),
        flags=frozenset(flags),
        l1d_kib=int(feat.l1d_kib),
        l2_kib=int(feat.l2_kib),
        l3_kib=int(feat.l3_kib),
        source=source,
        os_avx=bool(feat.os_avx),
        os_avx512=bool(feat.os_avx512),
    )


def probe_native(lib_path: Path | None = None) -> CpuProfile | None:
    path = Path(lib_path) if lib_path else _lib_path()
    if not path.exists():
        try:
            compile_probe()
        except (OSError, subprocess.CalledProcessError):
            return None
        path = _lib_path()
        if not path.exists():
            return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.hw_cpuid_probe.argtypes = [ctypes.POINTER(_CpuFeatures)]
        lib.hw_cpuid_probe.restype = ctypes.c_int
        feat = _CpuFeatures()
        rc = lib.hw_cpuid_probe(ctypes.byref(feat))
        if rc == 0:
            return None
        return _from_native_struct(feat, source=f"native:{path.name}")
    except OSError:
        return None


def probe_cli(cc: str = "gcc") -> CpuProfile | None:
    src = HERE / "cpuid_probe.c"
    exe = HERE / "cpuid_probe"
    try:
        subprocess.check_call(
            [cc, "-O2", "-DCPUID_PROBE_MAIN", "-o", str(exe), str(src)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        out = subprocess.check_output([str(exe)], text=True)
        raw = json.loads(out)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return None
    flags = [name for name in CPUID_FLAG_NAMES if raw.get(name)]
    return CpuProfile(
        arch="x86_64",
        vendor=str(raw.get("vendor", "unknown")),
        family=int(raw.get("family", 0)),
        model=int(raw.get("model", 0)),
        stepping=int(raw.get("stepping", 0)),
        flags=frozenset(flags),
        l1d_kib=int(raw.get("l1d_kib", 0)),
        l2_kib=int(raw.get("l2_kib", 0)),
        l3_kib=int(raw.get("l3_kib", 0)),
        source="cli",
        os_avx=bool(raw.get("os_avx", False)),
        os_avx512=bool(raw.get("os_avx512", False)),
    )


def _parse_cpuinfo_flags(text: str) -> set[str]:
    flags: set[str] = set()
    m = re.search(r"^flags\s*:\s*(.*)$", text, re.MULTILINE)
    if not m:
        return flags
    raw = set(m.group(1).split())
    for canon, aliases in PROC_FLAG_ALIASES.items():
        if any(a in raw for a in aliases):
            flags.add(canon)
    return flags


def _sysfs_cache_kib(index: int) -> int:
    p = Path(f"/sys/devices/system/cpu/cpu0/cache/index{index}/size")
    if not p.exists():
        return 0
    tok = p.read_text().strip()
    m = re.match(r"(\d+)([KMG]i?B?)?", tok, re.I)
    if not m:
        return 0
    n = int(m.group(1))
    unit = (m.group(2) or "K").upper()
    if unit.startswith("M"):
        n *= 1024
    elif unit.startswith("G"):
        n *= 1024 * 1024
    return n


def probe_procfs() -> CpuProfile:
    arch = platform.machine().lower() or "unknown"
    vendor = "unknown"
    family = 0
    model = 0
    stepping = 0
    flags: set[str] = set()
    notes = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text()
        vm = re.search(r"^vendor_id\s*:\s*(.*)$", text, re.MULTILINE)
        if vm:
            vendor = vm.group(1).strip()
        fm = re.search(r"^cpu family\s*:\s*(\d+)", text, re.MULTILINE)
        mm = re.search(r"^model\s*:\s*(\d+)", text, re.MULTILINE)
        sm = re.search(r"^stepping\s*:\s*(\d+)", text, re.MULTILINE)
        if fm:
            family = int(fm.group(1))
        if mm:
            model = int(mm.group(1))
        if sm:
            stepping = int(sm.group(1))
        flags = _parse_cpuinfo_flags(text)
    else:
        notes.append("no /proc/cpuinfo")

    if arch in {"aarch64", "arm64"}:
        notes.append("ARM64 host: x86 SIMD candidates are ineligible")
        flags = set()
    elif arch not in {"x86_64", "amd64"}:
        notes.append(f"non-x86_64 arch {arch}: x86 SIMD candidates are ineligible")
        flags = set()

    return CpuProfile(
        arch=arch,
        vendor=vendor,
        family=family,
        model=model,
        stepping=stepping,
        flags=frozenset(flags),
        l1d_kib=_sysfs_cache_kib(0),
        l2_kib=_sysfs_cache_kib(2),
        l3_kib=_sysfs_cache_kib(3),
        source="procfs",
        os_avx="avx2" in flags,
        os_avx512="avx512f" in flags,
        notes=tuple(notes),
    )


def probe_host() -> CpuProfile:
    """Native CPUID first, CLI second, /proc/cpuinfo last."""
    native = probe_native()
    if native is not None:
        return native
    cli = probe_cli()
    if cli is not None:
        return cli
    return probe_procfs()


def make_profile(
    *,
    arch: str = "x86_64",
    vendor: str = "GenuineIntel",
    family: int = 6,
    model: int = 0,
    stepping: int = 0,
    flags: Iterable[str] = (),
    l1d_kib: int = 48,
    l2_kib: int = 2048,
    l3_kib: int = 327680,
    source: str = "mock",
) -> CpuProfile:
    return CpuProfile(
        arch=arch,
        vendor=vendor,
        family=family,
        model=model,
        stepping=stepping,
        flags=frozenset(flags),
        l1d_kib=l1d_kib,
        l2_kib=l2_kib,
        l3_kib=l3_kib,
        source=source,
        os_avx="avx2" in set(flags),
        os_avx512="avx512f" in set(flags),
    )


if __name__ == "__main__":
    json.dump(probe_host().to_json(), sys.stdout, indent=2)
    sys.stdout.write("\n")
