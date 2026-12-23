#!/usr/bin/env python3
"""Architecture B: Reusable Verified Signed SIMD Tile Template Emitter.

Designed for direct import by Project B (rattle-spark) or any Rattle codegen backend
to emit formally verified signed int64 AVX-512 (vpcmpltq) and AVX2 (vpcmpgtq)
2048-row predicate tile kernels + matching AnTT specs and machine-code proofs,
with parameterized non-negative int64 thresholds (a > a_lo && c < c_hi && b_valid).
"""
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TemplateSpec:
    name: str
    isa_target: str
    lanes: int
    tile_rows: int
    mask_bytes: int
    signed_cmp_mnemonic: str
    rt_file: str
    proof_file: str


TEMPLATES = {
    "avx512_pred_tile": TemplateSpec(
        name="avx512_pred_tile",
        isa_target="x86-64-v4+vbmi2+vnni+vpopcntdq",
        lanes=8,
        tile_rows=2048,
        mask_bytes=256,
        signed_cmp_mnemonic="vpcmpltq",
        rt_file=str(HERE / "avx512_pred_tile.rt"),
        proof_file=str(HERE / "avx512_pred_tile_proof.antt"),
    ),
    "avx2_pred_tile": TemplateSpec(
        name="avx2_pred_tile",
        isa_target="x86-64-v3",
        lanes=4,
        tile_rows=2048,
        mask_bytes=256,
        signed_cmp_mnemonic="vpcmpgtq",
        rt_file=str(HERE / "avx2_pred_tile.rt"),
        proof_file=str(HERE / "avx2_pred_tile_proof.antt"),
    ),
}


def _check_thresholds(a_lo: int, c_hi: int) -> None:
    if not (0 <= a_lo < (1 << 31) and 0 <= c_hi < (1 << 31)):
        raise ValueError(f"Thresholds must fit non-negative imm32: got a_lo={a_lo}, c_hi={c_hi}")


def emit_pred_tile_avx512(crate_name: str, a_lo: int = 100, c_hi: int = 500) -> dict[str, str]:
    """Return {'rt': ..., 'proof': ..., 'spec_lane_match': ...} for signed AVX-512 vpcmpltq tile."""
    _check_thresholds(a_lo, c_hi)
    rt = (HERE / "avx512_pred_tile.rt").read_text()
    rt = rt.replace("mov rax (imm 100),", f"mov rax (imm {a_lo}),", 1)
    rt = rt.replace("mov rax (imm 500),", f"mov rax (imm {c_hi}),", 1)
    proof = (HERE / "avx512_pred_tile_proof.antt").read_text()
    proof = proof.replace("Rattle.superopt_worker.", f"Rattle.{crate_name}.")
    proof = proof.replace("≡ 100", f"≡ {a_lo}").replace("≡ 500", f"≡ {c_hi}")
    spec_lane = (
        f"abbrev pub lane_match : (a c : List ℤ) (b_valid : List ℕ) (j k : ℕ) → Bool\n"
        f"lane_match a c b_valid j k =\n"
        f"    ltb_ℤ (pos {a_lo}) (at_i64 a (8 * j + k))\n"
        f"    && ltb_ℤ (at_i64 c (8 * j + k)) (pos {c_hi})\n"
        f"    && has_bit (at b_valid j) k\n"
    )
    return {"rt": rt, "proof": proof, "spec_lane_match": spec_lane, "target": TEMPLATES["avx512_pred_tile"].isa_target}


def emit_pred_tile_avx2(crate_name: str, a_lo: int = 100, c_hi: int = 500) -> dict[str, str]:
    """Return {'rt': ..., 'proof': ..., 'spec_lane_match': ...} for pure signed AVX2 vpcmpgtq tile."""
    _check_thresholds(a_lo, c_hi)
    rt = (HERE / "avx2_pred_tile.rt").read_text()
    rt = rt.replace("mov rax (imm 100),", f"mov rax (imm {a_lo}),", 1)
    rt = rt.replace("mov rax (imm 500),", f"mov rax (imm {c_hi}),", 1)
    proof = (HERE / "avx2_pred_tile_proof.antt").read_text()
    proof = proof.replace("Rattle.superopt_worker.", f"Rattle.{crate_name}.")
    proof = proof.replace("≡ 100", f"≡ {a_lo}").replace("≡ 500", f"≡ {c_hi}")
    spec_lane = (
        f"abbrev pub lane_match : (a c : List ℤ) (b_valid : List ℕ) (j k : ℕ) → Bool\n"
        f"lane_match a c b_valid j k =\n"
        f"    ltb_ℤ (pos {a_lo}) (at_i64 a (8 * j + k))\n"
        f"    && ltb_ℤ (at_i64 c (8 * j + k)) (pos {c_hi})\n"
        f"    && has_bit (at b_valid j) k\n"
    )
    return {"rt": rt, "proof": proof, "spec_lane_match": spec_lane, "target": TEMPLATES["avx2_pred_tile"].isa_target}


def select_variant(n_rows: int, has_avx512: bool = True, has_avx2: bool = True) -> int:
    """Pillar 3 runtime variant selector matching superopt_worker::fused_dispatch_i64:
    1 = Scalar (n < 2048 or no SIMD), 2 = AVX2, 3 = AVX-512."""
    if n_rows < 2048:
        return 1
    if has_avx512:
        return 3
    if has_avx2:
        return 2
    return 1
