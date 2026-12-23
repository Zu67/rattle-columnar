"""SHA-256 spec lock: proved kernel sources must not drift silently.

Covers `kernels/` (full crate lock) and `kernels_worker/` (specs/proofs plus
extracted proved kernel definitions; unverified driver excluded).
"""
from spec_lock import (
    ANTT_REL,
    KERNELS,
    KERNELS_LOCK,
    PROVED_KERNEL_FNS,
    WORKER,
    WORKER_LOCK,
    antt_mismatches,
    extract_proved_kernels,
    kernels_lock_text,
    proved_kernel_mismatches,
    worker_lock_text,
)


def test_spec_lock_present_and_matches():
    assert KERNELS_LOCK.exists(), "kernels/spec_lock.sha256 missing; run verify_on_host.py"
    assert KERNELS_LOCK.read_text() == kernels_lock_text()


def test_kernel_crate_files_exist():
    assert (KERNELS / "main.rt").exists()
    assert (KERNELS / "specs" / "Lib.antt").exists()
    assert (KERNELS / "proofs" / "Invariants.antt").exists()
    assert (KERNELS / "proofs" / "Lib.antt").exists()
    assert (KERNELS / "proofs" / "PredTileAvx512.antt").exists()
    assert (KERNELS / "proofs" / "PredTileAvx2.antt").exists()


def test_worker_spec_lock_present_and_matches():
    assert WORKER_LOCK.exists(), "kernels_worker/spec_lock.sha256 missing"
    assert WORKER_LOCK.read_text() == worker_lock_text()


def test_worker_crate_files_exist():
    assert (WORKER / "main.rt").exists()
    for rel in ANTT_REL:
        assert (WORKER / rel).exists(), rel


def test_worker_specs_and_proofs_match_kernels_byte_for_byte():
    assert antt_mismatches() == []


def test_worker_proved_kernel_definitions_match_kernels():
    assert proved_kernel_mismatches() == []
    k = extract_proved_kernels((KERNELS / "main.rt").read_text())
    w = extract_proved_kernels((WORKER / "main.rt").read_text())
    assert list(k) == list(PROVED_KERNEL_FNS)
    for name in PROVED_KERNEL_FNS:
        assert k[name] == w[name]
        assert f"fn {name}" in k[name]
    # Extractor must include the body, not stop at `requires { ... }`.
    assert "let mut m: u32 = 0;" in k["pred_byte_ref"]
    assert "fused_avx512_i64" in k["fused_dispatch_i64"]


def test_tamper_to_worker_specs_proofs_or_proved_kernels_is_caught():
    """Deliberate negative control: a silent edit of worker specs or proved kernels must fail."""
    spec = (WORKER / "specs" / "Lib.antt").read_bytes()
    proof = (WORKER / "proofs" / "PredTileAvx512.antt").read_bytes()
    k_spec = (KERNELS / "specs" / "Lib.antt").read_bytes()
    k_proof = (KERNELS / "proofs" / "PredTileAvx512.antt").read_bytes()
    assert spec == k_spec and proof == k_proof
    assert spec + b"\n// tamper\n" != k_spec
    assert proof.replace(b"IsPredTile", b"IsPredTIle", 1) != k_proof

    src = (WORKER / "main.rt").read_text()
    good = extract_proved_kernels(src)
    tampered_src = src.replace("let mut m: u32 = 0;", "let mut m: u32 = 1;", 1)
    assert tampered_src != src
    bad = extract_proved_kernels(tampered_src)
    assert bad["pred_byte_ref"] != good["pred_byte_ref"]
    assert proved_kernel_mismatches(worker_src=tampered_src) == ["pred_byte_ref"]

    lock = worker_lock_text()
    assert sha_line_changes_when_antt_changes(lock)


def sha_line_changes_when_antt_changes(lock: str) -> bool:
    """Sanity: worker lock actually hashes the AnTT files (not only main.rt)."""
    from spec_lock import sha256_bytes

    spec_hash = sha256_bytes((WORKER / "specs" / "Lib.antt").read_bytes())
    return f"{spec_hash}  specs/Lib.antt" in lock
