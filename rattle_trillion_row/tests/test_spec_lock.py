"""SHA-256 spec lock: verified kernel sources must not drift silently."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "kernels"
LOCK = K / "spec_lock.sha256"


def _files():
    files = []
    for p in sorted(K.rglob("*")):
        if p.suffix in {".rt", ".antt"} and p.is_file():
            files.append(p)
    return files


def current_lock_text() -> str:
    lines = []
    h_all = hashlib.sha256()
    for p in _files():
        data = p.read_bytes()
        d = hashlib.sha256(data).hexdigest()
        rel = p.relative_to(K).as_posix()
        lines.append(f"{d}  {rel}")
        h_all.update(rel.encode())
        h_all.update(b"\0")
        h_all.update(data)
    lines.append(f"{h_all.hexdigest()}  *AGGREGATE*")
    return "\n".join(lines) + "\n"


def test_spec_lock_present_and_matches():
    assert LOCK.exists(), "kernels/spec_lock.sha256 missing; run verify_on_host.py --lock"
    assert LOCK.read_text() == current_lock_text()


def test_kernel_crate_files_exist():
    assert (K / "main.rt").exists()
    assert (K / "specs" / "Lib.antt").exists()
    assert (K / "proofs" / "Invariants.antt").exists()
    assert (K / "proofs" / "Lib.antt").exists()
    assert (K / "proofs" / "PredTileAvx512.antt").exists()
    assert (K / "proofs" / "PredTileAvx2.antt").exists()
