#!/usr/bin/env python3
"""Programmatic Rattle compiler, verifier, and .so builder (direct CLI, zero Bazel overhead)."""
import os
import shutil
import subprocess
import time
from pathlib import Path

def _discover_rattle_root() -> Path:
    """Locate an anthropics/rattle checkout.

    Order: $RATTLE_ROOT, then $RATTLE_BIN's typical `<root>/build/rattle`
    layout, then `rattle` on PATH, then `~/rattle`.
    """
    env = os.environ.get("RATTLE_ROOT")
    if env:
        return Path(env)
    env_bin = os.environ.get("RATTLE_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.parent.name == "build":
            return p.parent.parent
        return p.parent
    which = shutil.which("rattle")
    if which:
        p = Path(which).resolve()
        if p.parent.name == "build":
            return p.parent.parent
        return p.parent
    return Path.home() / "rattle"


# Toolchain locations. Override with RATTLE_ROOT / RATTLE_BIN / RATTLE_ANTT_ROOT.
RATTLE_ROOT = _discover_rattle_root()
ANTT_ROOT = Path(os.environ.get("RATTLE_ANTT_ROOT", str(RATTLE_ROOT.parent / "antt")))
BAZEL_BIN = RATTLE_ROOT / "bazel-bin"
RATTLE_BIN = Path(os.environ["RATTLE_BIN"]) if os.environ.get("RATTLE_BIN") else (RATTLE_ROOT / "build" / "rattle")

# Prebuilt standard library crates in dependency order

def _find_call_table() -> Path:
    """Locate the Bazel external 'call_table' logic sources.

    Honors RATTLE_CALL_TABLE; otherwise searches the Bazel output base under
    ~/.cache/bazel/_bazel_<user>/<hash>/external (or $BAZEL_OUTPUT_USER_ROOT) for external/+call_table+call_table/src.
    """
    env = os.environ.get("RATTLE_CALL_TABLE")
    if env:
        return Path(env)
    roots = []
    if os.environ.get("BAZEL_OUTPUT_USER_ROOT"):
        roots.append(Path(os.environ["BAZEL_OUTPUT_USER_ROOT"]))
    roots.append(Path.home() / ".cache" / "bazel")
    for root in roots:
        for cand in sorted(root.glob("*/*/external/+call_table+call_table/src")):
            return cand
    # Fall back to a conventional location; verification will report a clear error if absent.
    return RATTLE_ROOT / "external" / "+call_table+call_table" / "src"

STD_CRATES = ["core", "os", "global", "access", "alloc", "heap", "std"]

# Logic libraries matching bazel/BUILD.bazel
LOGIC_LIBS = [
    ("std", ANTT_ROOT / "lib" / "src"),
    ("native", ANTT_ROOT / "lib" / "native" / "src"),
    ("collections", ANTT_ROOT / "port" / "collections" / "src"),
    ("seplogic", ANTT_ROOT / "port" / "seplogic" / "src"),
    ("RattleIntegers", RATTLE_ROOT / "logic/semantics/integers/src"),
    ("RattleTrees", RATTLE_ROOT / "logic/semantics/trees/src"),
    ("RattleIeee", RATTLE_ROOT / "logic/semantics/ieee/src"),
    ("RattleLanguage", RATTLE_ROOT / "logic/semantics/language/src"),
    ("RattleTypeCheck", RATTLE_ROOT / "logic/guarantees/typecheck/src"),
    ("RattleMemory", RATTLE_ROOT / "logic/semantics/memory/src"),
    ("RattleDenotation", RATTLE_ROOT / "logic/semantics/denotation/src"),
    ("RattleMachine", RATTLE_ROOT / "logic/semantics/machine/src"),
    ("RattleGuarantees", RATTLE_ROOT / "logic/guarantees/src"),
    ("RattleLinuxInputs", RATTLE_ROOT / "logic/linux/inputs/src"),
    ("RattleAssembly", RATTLE_ROOT / "logic/assembly/src"),
    ("RattleRoutines", RATTLE_ROOT / "logic/routines/src"),
    ("RattleCallTable", _find_call_table()),
    ("RattleLinux", RATTLE_ROOT / "logic/linux/calls/src"),
    ("RattleAssertions", RATTLE_ROOT / "logic/assertions/src"),
    ("RattleTriples", RATTLE_ROOT / "logic/triples/src"),
    ("RattleOwnership", RATTLE_ROOT / "logic/ownership/src"),
    ("RattleSpecs", RATTLE_ROOT / "logic/specs/src"),
    ("RattleLinuxSignatures", RATTLE_ROOT / "logic/linux/signatures/src"),
    ("RattleDescriptions", RATTLE_ROOT / "logic/descriptions/src"),
    ("RattleGenerated", RATTLE_ROOT / "logic/generated/src"),
    ("RattleSep", RATTLE_ROOT / "logic/sep/src"),
    ("RattleTypes", RATTLE_ROOT / "logic/types/src"),
    ("RattleContracts", RATTLE_ROOT / "logic/contracts/src"),
    ("RattleStatements", RATTLE_ROOT / "logic/statements/src"),
    ("RattleCoroutines", RATTLE_ROOT / "logic/coroutines/src"),
    ("RattleTyping", RATTLE_ROOT / "logic/typing/src"),
    ("RattleFutures", RATTLE_ROOT / "logic/futures/src"),
    ("RattleGlue", RATTLE_ROOT / "logic/glue/src"),
    ("reals", ANTT_ROOT / "lib/reals/src"),
    ("RattleFloats", RATTLE_ROOT / "logic/floats/src"),
    ("RattleForeign", RATTLE_ROOT / "logic/foreign/src"),
    ("RattleSwapping", RATTLE_ROOT / "logic/swapping/src"),
    ("text", ANTT_ROOT / "lib/native-text/src"),
    ("RattleChecker", RATTLE_ROOT / "logic/checker/src"),
    ("RattleLinuxDescriptors", RATTLE_ROOT / "logic/linux/descriptors/src"),
    ("RattleReordering", RATTLE_ROOT / "logic/reordering/src"),
]
LINUX_LOGIC_EXTRA = [
    ("RattleLinuxHost", RATTLE_ROOT / "logic/linux/host/src"),
]

CHECKED_LOGIC = BAZEL_BIN / "bazel" / "checked_logic"
CHECKED_LINUX_LOGIC = BAZEL_BIN / "bazel" / "checked_linux_logic"
LOGIC_HASHES = BAZEL_BIN / "bazel" / "logic.hashes"
LINUX_LOGIC_HASHES = BAZEL_BIN / "bazel" / "linux_logic.hashes"


def lib_file(crate: str, ext: str) -> str:
    return str(BAZEL_BIN / "library" / crate / f"{crate}.{ext}")


def logic_args(linux: bool = False) -> list[str]:
    args = [
        "--checked-logic", str(CHECKED_LINUX_LOGIC if linux else CHECKED_LOGIC),
        "--logic-hashes", str(LINUX_LOGIC_HASHES if linux else LOGIC_HASHES),
    ]
    libs = LOGIC_LIBS + (LINUX_LOGIC_EXTRA if linux else [])
    for name, folder in libs:
        args += ["--logic", f"{name}={folder}"]
    return args


def run_cmd(cmd: list[str], cwd: str | None = None, check: bool = True) -> tuple[float, subprocess.CompletedProcess]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if check and p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}) in {dt:.3f}s:\n"
            f"CMD: {' '.join(cmd[:12])} ...\n"
            f"STDOUT:\n{p.stdout[-2000:]}\nSTDERR:\n{p.stderr[-2000:]}"
        )
    return dt, p


def verify_and_build_binary(
    crate_name: str,
    root_rt: str,
    out_dir: str,
    deps: list[dict] | None = None,
    specs: list[tuple[str, str]] | None = None,
    proofs: list[tuple[str, str]] | None = None,
    o3: bool = True,
    processor: str | None = None,
    threads: int = 8,
    use_std: bool = True,
) -> dict:
    """Compile and formally verify a standalone Rattle executable via theorem + verdict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    deps = deps or []
    specs = specs or []
    proofs = proofs or []
    timings = {}

    std_list = STD_CRATES if use_std else ["core"]
    direct_std = std_list

    # 1. Interface + codegen-interface + bodies (fast hints for optimizer)
    iface = str(out / f"{crate_name}.rti")
    cgiface = str(out / f"{crate_name}.rtc")
    bodies = str(out / f"{crate_name}.rtb")
    export = str(out / f"{crate_name}.rtg")

    dep_ifaces = [lib_file(c, "rti") for c in direct_std] + [d["rti"] for d in deps]
    dep_cgifaces = [lib_file(c, "rtc") for c in std_list] + [d["rtc"] for d in deps]

    cmd_iface = [str(RATTLE_BIN), "interface", "--crate-name", crate_name, "--output", iface, "--codegen-output", cgiface, "--threads", str(threads)]
    for f in dep_ifaces:
        cmd_iface += ["--interface", f]
    for f in dep_cgifaces:
        cmd_iface += ["--codegen-interface", f]
    cmd_iface.append(root_rt)
    timings["interface_s"], _ = run_cmd(cmd_iface)

    cmd_bodies = [str(RATTLE_BIN), "bodies", "--crate-name", crate_name, "--output", bodies, "--export-output", export, "--threads", str(threads)]
    for f in dep_ifaces:
        cmd_bodies += ["--interface", f]
    for f in dep_cgifaces:
        cmd_bodies += ["--codegen-interface", f]
    cmd_bodies.append(root_rt)
    timings["bodies_s"], _ = run_cmd(cmd_bodies)

    # 2. Theorem (formal proof checking)
    theorem = str(out / f"{crate_name}.theorem")
    cmd_thm = [str(RATTLE_BIN), "theorem", "--crate-name", crate_name, "--output", theorem, "--threads", str(threads), "--untracked"]
    cmd_thm += logic_args(linux=False)
    for f in dep_ifaces:
        cmd_thm += ["--interface", f]
    for f in dep_cgifaces:
        cmd_thm += ["--codegen-interface", f]
    # contracts: all std library crates + direct deps
    for c in std_list:
        cmd_thm += ["--contracts", lib_file(c, "contracts")]
    for d in deps:
        cmd_thm += ["--contracts", d["contracts"]]
    for name, path in specs:
        cmd_thm += ["--spec", f"{name}={path}"]
    for name, path in proofs:
        cmd_thm += ["--antt", f"{name}={path}"]
    if processor:
        cmd_thm += ["--processor", processor]
    cmd_thm.append(root_rt)
    timings["theorem_s"], _ = run_cmd(cmd_thm)

    # 3. Verdict (whole-program theorem linking + verified codegen)
    binary = str(out / crate_name)
    cmd_ver = [str(RATTLE_BIN), "verdict", "--crate-name", crate_name, "--output", binary, "--threads", str(threads)]
    cmd_ver += logic_args(linux=True)
    if o3:
        cmd_ver.append("-O3")
    if processor:
        cmd_ver += ["--processor", processor]
    # bodies hints
    for c in std_list:
        cmd_ver += ["--bodies", lib_file(c, "rtb")]
    for d in deps:
        cmd_ver += ["--bodies", d["rtb"]]
    cmd_ver += ["--bodies", bodies]
    # theorems in dependency order
    for c in std_list:
        cmd_ver.append(lib_file(c, "theorem"))
    for d in deps:
        cmd_ver.append(d["theorem"])
    cmd_ver.append(theorem)
    timings["verdict_s"], _ = run_cmd(cmd_ver)

    os.chmod(binary, 0o755)
    timings["total_s"] = sum(timings.values())
    return {"binary": binary, "theorem": theorem, "timings": timings}


def verify_library(
    crate_name: str,
    root_rt: str,
    out_dir: str,
    deps: list[dict] | None = None,
    specs: list[tuple[str, str]] | None = None,
    proofs: list[tuple[str, str]] | None = None,
    processor: str | None = None,
    threads: int = 8,
    use_std: bool = True,
) -> dict:
    """Compile and formally verify a reusable Rattle library crate (contracts + theorem + typing)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    deps = deps or []
    specs = specs or []
    proofs = proofs or []
    timings = {}

    std_list = STD_CRATES if use_std else ["core"]
    direct_std = std_list

    iface = str(out / f"{crate_name}.rti")
    cgiface = str(out / f"{crate_name}.rtc")
    bodies = str(out / f"{crate_name}.rtb")
    export = str(out / f"{crate_name}.rtg")
    contracts = str(out / f"{crate_name}.contracts")
    theorem = str(out / f"{crate_name}.theorem")
    typing = str(out / f"{crate_name}.typing")

    dep_ifaces = [lib_file(c, "rti") for c in direct_std] + [d["rti"] for d in deps]
    dep_cgifaces = [lib_file(c, "rtc") for c in std_list] + [d["rtc"] for d in deps]

    cmd_iface = [str(RATTLE_BIN), "interface", "--crate-name", crate_name, "--output", iface, "--codegen-output", cgiface, "--threads", str(threads)]
    for f in dep_ifaces:
        cmd_iface += ["--interface", f]
    for f in dep_cgifaces:
        cmd_iface += ["--codegen-interface", f]
    cmd_iface.append(root_rt)
    timings["interface_s"], _ = run_cmd(cmd_iface)

    cmd_bodies = [str(RATTLE_BIN), "bodies", "--crate-name", crate_name, "--output", bodies, "--export-output", export, "--threads", str(threads)]
    for f in dep_ifaces:
        cmd_bodies += ["--interface", f]
    for f in dep_cgifaces:
        cmd_bodies += ["--codegen-interface", f]
    cmd_bodies.append(root_rt)
    timings["bodies_s"], _ = run_cmd(cmd_bodies)

    # Contracts
    cmd_con = [str(RATTLE_BIN), "contracts", "--crate-name", crate_name, "--output", contracts, "--threads", str(threads), "--untracked", "--library-crates", ",".join(std_list)]
    cmd_con += logic_args(linux=False)
    for f in dep_ifaces:
        cmd_con += ["--interface", f]
    for f in dep_cgifaces:
        cmd_con += ["--codegen-interface", f]
    for c in std_list:
        cmd_con += ["--contracts", lib_file(c, "contracts")]
    for d in deps:
        cmd_con += ["--contracts", d["contracts"]]
    for name, path in specs:
        cmd_con += ["--antt", f"{name}={path}"]
    cmd_con.append(root_rt)
    timings["contracts_s"], _ = run_cmd(cmd_con)

    # Theorem
    cmd_thm = [str(RATTLE_BIN), "theorem", "--crate-name", crate_name, "--output", theorem, "--threads", str(threads), "--untracked"]
    cmd_thm += logic_args(linux=False)
    for f in dep_ifaces:
        cmd_thm += ["--interface", f]
    for f in dep_cgifaces:
        cmd_thm += ["--codegen-interface", f]
    for c in std_list:
        cmd_thm += ["--contracts", lib_file(c, "contracts")]
    for d in deps:
        cmd_thm += ["--contracts", d["contracts"]]
    cmd_thm += ["--contracts", contracts]
    for name, path in proofs:
        cmd_thm += ["--antt", f"{name}={path}"]
    if processor:
        cmd_thm += ["--processor", processor]
    cmd_thm.append(root_rt)
    timings["theorem_s"], _ = run_cmd(cmd_thm)

    # Typing
    cmd_typ = [str(RATTLE_BIN), "typing", "--crate-name", crate_name, "--output", typing, "--threads", str(threads)]
    cmd_typ += logic_args(linux=False)
    for c in std_list:
        cmd_typ += ["--contracts", lib_file(c, "contracts")]
    for d in deps:
        cmd_typ += ["--contracts", d["contracts"]]
    cmd_typ.append(theorem)
    timings["typing_s"], _ = run_cmd(cmd_typ)

    timings["total_s"] = sum(timings.values())
    return {
        "name": crate_name,
        "rti": iface,
        "rtc": cgiface,
        "rtb": bodies,
        "rtg": export,
        "contracts": contracts,
        "theorem": theorem,
        "typing": typing,
        "timings": timings,
    }


def build_shared_object(
    crate_name: str,
    root_rt: str,
    out_dir: str,
    deps: list[dict] | None = None,
    o3: bool = True,
    threads: int = 8,
    use_std: bool = True,
) -> dict:
    """Build a C-ABI .so shared library callable via dlopen / Python ctypes."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    deps = deps or []
    timings = {}

    std_list = STD_CRATES if use_std else ["core"]
    direct_std = std_list

    iface = str(out / f"{crate_name}.rti")
    cgiface = str(out / f"{crate_name}.rtc")
    bodies = str(out / f"{crate_name}.rtb")
    export = str(out / f"{crate_name}.rtg")
    obj = str(out / f"{crate_name}.o3.rto")
    imports_o = str(out / f"{crate_name}.imports.o")
    image_so = str(out / f"{crate_name}.image.so")
    final_so = str(out / f"lib{crate_name}.so")

    dep_ifaces = [lib_file(c, "rti") for c in direct_std] + [d["rti"] for d in deps]
    dep_cgifaces = [lib_file(c, "rtc") for c in std_list] + [d["rtc"] for d in deps]

    cmd_iface = [str(RATTLE_BIN), "interface", "--crate-name", crate_name, "--output", iface, "--codegen-output", cgiface, "--threads", str(threads)]
    for f in dep_ifaces:
        cmd_iface += ["--interface", f]
    for f in dep_cgifaces:
        cmd_iface += ["--codegen-interface", f]
    cmd_iface.append(root_rt)
    timings["interface_s"], _ = run_cmd(cmd_iface)

    cmd_bodies = [str(RATTLE_BIN), "bodies", "--crate-name", crate_name, "--output", bodies, "--export-output", export, "--threads", str(threads)]
    for f in dep_ifaces:
        cmd_bodies += ["--interface", f]
    for f in dep_cgifaces:
        cmd_bodies += ["--codegen-interface", f]
    cmd_bodies.append(root_rt)
    timings["bodies_s"], _ = run_cmd(cmd_bodies)

    # Whole-program O3 object covering std + deps + crate
    cmd_obj = [str(RATTLE_BIN), "object", "--crate-name", crate_name, "--output", obj, "--threads", str(threads)]
    if o3:
        cmd_obj += ["-O3", "--whole-program"]
    for c in std_list:
        cmd_obj.append(lib_file(c, "rtb"))
    for d in deps:
        cmd_obj.append(d["rtb"])
    cmd_obj.append(bodies)
    timings["object_s"], _ = run_cmd(cmd_obj)

    # Imports ELF object
    cmd_imp = [str(RATTLE_BIN), "imports", "--crate-name", crate_name, "--output", imports_o, "--threads", str(threads), obj]
    timings["imports_s"], _ = run_cmd(cmd_imp)

    # Link shared image with gcc -shared -Wl,-z,nodelete
    cmd_cc = ["gcc", "-shared", "-Wl,-z,nodelete", imports_o, "-lc", "-o", image_so]
    timings["gcc_image_s"], _ = run_cmd(cmd_cc)

    # Join Rattle machine code into the shared image
    cmd_link = [str(RATTLE_BIN), "link", "--crate-name", crate_name, "--output", final_so, "--unproved", "--image", image_so, "--threads", str(threads), obj]
    timings["link_s"], _ = run_cmd(cmd_link)

    os.chmod(final_so, 0o755)
    timings["total_s"] = sum(timings.values())
    return {"so": final_so, "timings": timings}


if __name__ == "__main__":
    print("Rattle driver ready:", RATTLE_BIN)
