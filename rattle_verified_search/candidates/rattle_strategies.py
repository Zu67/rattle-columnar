"""Level-5 provable Rattle candidate bodies + zero-axiom AnTT proof witnesses.

Every candidate reproduces the IMMUTABLE locked requires/ensures contract and
is checked by `rattle theorem` + `rattle verdict -O3` against locked `specs.antt`.
Zero `axiom`, `admit`, `sorry`, `postulate`, `unsafe`, or `--unproved`.
"""

from __future__ import annotations

from rattle_verified_search.verifier.proofs import (
    _HARNESS_INVARIANTS_AFFINE,
    _HARNESS_INVARIANTS_REDUCE,
)

# ---------------------------------------------------------------------------
# Shared AnTT lemmas for affine & reduce proofs
# ---------------------------------------------------------------------------

_AFFINE_PROOF_HEADER = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
from Rattle.core.specs.Lemmas.Auto use with_elements
from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌/◌, ◌%◌, ◌<◌, ◌≤◌
from native.Nat use le_of_suc-le-suc, not-suc-le-zero
from native.List use get_elem?, get_or, length, length-set, set, take
from std.List use List, [], ◌++◌, ◌∷◌
from std.Logic use inl, inr
from std.Option use Option, none, some
from std.Path use ap, refl, sym, ◌≡◌
from Rattle.{{CRATE}}.specs use
    bit_valid_at, row_matches_val, row_matches, checked_mul3_add_post,
    row_proj_val, row_proj_ovf, row_proj, row_valid_byte,
    fused_expected_vals, fused_expected_valid
"""

_AFFINE_COMMON_LEMMAS = """
get_or_of_some {ℓ} : {A : Type ℓ} → (l : List A) → (i : ℕ) → (x d : A)
    → get_elem? l i ≡ some x
    → get_or l i d ≡ x
get_or_of_some [] i x d h = grind only (h)
get_or_of_some (a ∷ xs) zero x d h = grind only (h)
get_or_of_some (a ∷ xs) (suc i) x d h = get_or_of_some xs i x d h

take_set_snoc {ℓ} : {A : Type ℓ} → (l : List A) → (w : ℕ) → (v : A)
    → w < length l
    → take (suc w) (set l w v) ≡ take w l ++ (v ∷ [])
take_set_snoc [] w v h = absurd (not-suc-le-zero h)
take_set_snoc (x ∷ xs) zero v h = refl
take_set_snoc (x ∷ xs) (suc w) v h =
    ap (λ r. x ∷ r) (take_set_snoc xs w v (le_of_suc-le-suc h))

take_set_ge {ℓ} : {A : Type ℓ} → (l : List A) → (w k : ℕ) → (v : A)
    → w ≤ k
    → take w (set l k v) ≡ take w l
take_set_ge [] w k v h = refl
take_set_ge (x ∷ xs) zero k v h = refl
take_set_ge (x ∷ xs) (suc w) zero v h = absurd (not-suc-le-zero h)
take_set_ge (x ∷ xs) (suc w) (suc k) v h =
    ap (λ r. x ∷ r) (take_set_ge xs w k v (le_of_suc-le-suc h))

pub fused_row_matches-returns {𝓁} : fused_row_matches-returns-goal {𝓁}
fused_row_matches-returns known =
    grind (with_elements, get_or_of_some)

pub checked_mul3_add_i64-returns {𝓁} : checked_mul3_add_i64-returns-goal {𝓁}
unfolding checked_mul3_add_post
checked_mul3_add_i64-returns known =
    grind

pub checked_mul3_add_sr_i64-returns {𝓁} : checked_mul3_add_sr_i64-returns-goal {𝓁}
unfolding checked_mul3_add_post
checked_mul3_add_sr_i64-returns known =
    grind
"""

_REDUCE_PROOF_HEADER = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
from Rattle.core.specs.Lemmas.Auto use with_elements
from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌/◌, ◌%◌, ◌<◌, ◌≤◌
from native.List use get_elem?, get_or, length
from std.List use List, [], ◌∷◌
from std.Logic use inl, inr
from std.Option use Option, none, some
from std.Path use ◌≡◌
from Rattle.{{CRATE}}.specs use
    bit_valid_at, flag_selected, row_selected_val,
    masked_dot_acc, step_ovf, masked_dot_ovf_bool, masked_dot_ovf
"""

_REDUCE_COMMON_LEMMAS = """
get_or_of_some {ℓ} : {A : Type ℓ} → (l : List A) → (i : ℕ) → (x d : A)
    → get_elem? l i ≡ some x
    → get_or l i d ≡ x
get_or_of_some [] i x d h = grind only (h)
get_or_of_some (a ∷ xs) zero x d h = grind only (h)
get_or_of_some (a ∷ xs) (suc i) x d h = get_or_of_some xs i x d h

pub row_selected-returns {𝓁} : row_selected-returns-goal {𝓁}
row_selected-returns known =
    grind (with_elements, get_or_of_some)
"""

# ---------------------------------------------------------------------------
# 1. Filtered Affine: step_affine_row helper (used by unrolled_4x, unrolled_4x_branchless_v3, simd_avx512)
# ---------------------------------------------------------------------------

AFFINE_STEP_HELPER_RT = """
#[inline]
#[total]
#[never_panics]
fn step_affine_row(
    a: &[i64],
    b: &[i64],
    c: &[i64],
    b_valid: &[u8],
    out: &mut [i64],
    out_valid: &mut [u8],
    i: usize,
    written: usize,
) -> usize
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length c.now)
        × (length a.now ≤ length out.old)
        × (length a.now ≤ length b_valid.now * 8)
        × (length a.now ≤ length out_valid.old)
        × (i < length a.now)
        × (written ≤ i)
        × (take written out.old ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now i)
        × (take written out_valid.old ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now i)
    }
    ensures {
        (result ≤ i + 1)
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (i + 1))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (i + 1))
    }
{
    let ai = a[i];
    let ci = c[i];
    if fused_row_matches(ai, ci, b_valid, i) {
        let pair = checked_mul3_add_i64(ai, b[i]);
        out[written] = pair.0;
        out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
        written + 1
    } else {
        written
    }
}
"""

AFFINE_STEP_BRANCHLESS_HELPER_RT = """
#[inline]
#[total]
#[never_panics]
fn step_affine_row(
    a: &[i64],
    b: &[i64],
    c: &[i64],
    b_valid: &[u8],
    out: &mut [i64],
    out_valid: &mut [u8],
    i: usize,
    written: usize,
) -> usize
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length c.now)
        × (length a.now ≤ length out.old)
        × (length a.now ≤ length b_valid.now * 8)
        × (length a.now ≤ length out_valid.old)
        × (i < length a.now)
        × (written ≤ i)
        × (take written out.old ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now i)
        × (take written out_valid.old ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now i)
    }
    ensures {
        (result ≤ i + 1)
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (i + 1))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (i + 1))
    }
{
    let ai = a[i];
    let ci = c[i];
    let m = fused_row_matches(ai, ci, b_valid, i);
    let pair = checked_mul3_add_i64(ai, b[i]);
    out[written] = pair.0;
    out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
    if m { written + 1 } else { written }
}
"""

AFFINE_UNROLL4_BODY_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        if i + 4 <= n {
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 1, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 2, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 3, written);
            i = i + 4;
        } else {
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i, written);
            i = i + 1;
        }
    }
    written"""

AFFINE_STEP_PROOF = (
    _AFFINE_PROOF_HEADER
    + """from Rattle.{{CRATE}}.crate.needs use
    fused_row_matches-returns-goal,
    checked_mul3_add_i64-returns-goal,
    checked_mul3_add_sr_i64-returns-goal,
    step_affine_row-returns-goal
"""
    + _AFFINE_COMMON_LEMMAS
    + """
pub step_affine_row-returns {𝓁} : step_affine_row-returns-goal {𝓁}
unfolding checked_mul3_add_post
step_affine_row-returns known =
    let next_i : known.args.i + 1 ≡ suc known.args.i = grind_qf in
    grind (with_elements, get_or_of_some, take_set_snoc, take_set_ge, length-set, next_i)
"""
)

# ---------------------------------------------------------------------------
# 2. Filtered Affine: tiled_l2_small / tiled_l2_large
# ---------------------------------------------------------------------------

AFFINE_TILE_HELPER_RT = """
#[inline]
#[total]
#[never_panics]
fn process_affine_tile(
    a: &[i64],
    b: &[i64],
    c: &[i64],
    b_valid: &[u8],
    out: &mut [i64],
    out_valid: &mut [u8],
    start: usize,
    end: usize,
    written_in: usize,
) -> usize
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length c.now)
        × (length a.now ≤ length out.old)
        × (length a.now ≤ length b_valid.now * 8)
        × (length a.now ≤ length out_valid.old)
        × (start ≤ end)
        × (end ≤ length a.now)
        × (written_in ≤ start)
        × (take written_in out.old ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now start)
        × (take written_in out_valid.old ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now start)
    }
    ensures {
        (result ≤ end)
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now end)
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now end)
    }
{
    let mut written = written_in;
    let mut i = start;
    while i < end {
        let ai = a[i];
        let ci = c[i];
        if fused_row_matches(ai, ci, b_valid, i) {
            let pair = checked_mul3_add_i64(ai, b[i]);
            out[written] = pair.0;
            out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
            written = written + 1;
        }
        i = i + 1;
    }
    written
}
"""


def affine_tiled_body_rt(tile: int) -> str:
    return f"""\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {{
        let end = if n - i < {tile} {{ n }} else {{ i + {tile} }};
        written = process_affine_tile(a, b, c, b_valid, out, out_valid, i, end, written);
        i = end;
    }}
    written"""


AFFINE_TILED_INV = """from native.List use take, length
from Rattle.{{CRATE}}.specs use fused_expected_vals, fused_expected_valid
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ◌≤◌, ◌-◌
from Rattle.{{CRATE}}.crate.given use
    filtered_affine_project_i64-given,
    process_affine_tile-given,
    h_read_exact_fd-given, h_write_exact_fd-given,
    h_bytes_to_i64_slice-given, h_i64_slice_to_bytes-given, h_bench_loop-given
from std.Path use ◌≡◌
""" + _HARNESS_INVARIANTS_AFFINE + """
abbrev pub process_affine_tile {𝓁} : process_affine_tile-given {𝓁, _}
process_affine_tile = record {
  loop-i = λ now.
    (now.i ≤ now.args.end)
    × (now.written ≤ now.i)
    × (length now.out.old ≡ length now.args.out.old)
    × (length now.out_valid.old ≡ length now.args.out_valid.old)
    × (take now.written now.out.old ≡ fused_expected_vals now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now now.i)
    × (take now.written now.out_valid.old ≡ fused_expected_valid now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now now.i);
  loop-i-measure = λ now. now.args.end - now.i;
}

abbrev pub filtered_affine_project_i64 {𝓁} : filtered_affine_project_i64-given {𝓁, _}
filtered_affine_project_i64 = record {
}
"""

AFFINE_TILED_PROOF = (
    _AFFINE_PROOF_HEADER
    + """from Rattle.{{CRATE}}.crate.needs use
    fused_row_matches-returns-goal,
    checked_mul3_add_i64-returns-goal,
    checked_mul3_add_sr_i64-returns-goal,
    process_affine_tile-loop-i-preserved-goal
"""
    + _AFFINE_COMMON_LEMMAS
    + """
pub process_affine_tile-loop-i-preserved {𝓁} : process_affine_tile-loop-i-preserved-goal {𝓁}
unfolding checked_mul3_add_post
process_affine_tile-loop-i-preserved known =
    let next_i : known.i.result ≡ suc known.loop-i.i =
      grind only (known.i.is) in
    grind (with_elements, get_or_of_some, take_set_snoc, take_set_ge, length-set, next_i)
"""
)

# ---------------------------------------------------------------------------
# 3. Filtered Affine: unfused_materialized (2-pass tile materialize + compact)
# ---------------------------------------------------------------------------

AFFINE_UNFUSED_HELPERS_RT = """
ghost { from native.List use get_or };
ghost { from std.Bool use cond };

#[inline]
#[total]
#[never_panics]
fn fill_pred_tile(
    a: &[i64],
    c: &[i64],
    b_valid: &[u8],
    pred: &mut [u8; 256],
    base: usize,
    tlen: usize,
)
    requires {
        (length a.now ≡ length c.now)
        × (length a.now ≤ length b_valid.now * 8)
        × (tlen ≤ 256)
        × (base + tlen ≤ length a.now)
    }
    ensures {
        (length pred.new ≡ 256)
        × ((k : ℕ) → k < tlen →
            get_or pred.new k 0 ≡ cond (specs.row_matches a.now c.now b_valid.now (base + k)) 1 0)
    }
{
    let mut k: usize = 0;
    while k < tlen {
        let idx = base + k;
        pred[k] = if fused_row_matches(a[idx], c[idx], b_valid, idx) { 1u8 } else { 0u8 };
        k = k + 1;
    }
}

#[inline]
#[total]
#[never_panics]
fn compact_pred_tile(
    a: &[i64],
    b: &[i64],
    c: &[i64],
    b_valid: &[u8],
    pred: &[u8; 256],
    out: &mut [i64],
    out_valid: &mut [u8],
    base: usize,
    tlen: usize,
    written_in: usize,
) -> usize
    requires {
        ((k : ℕ) → k < tlen →
            get_or pred.now k 0 ≡ cond (specs.row_matches a.now c.now b_valid.now (base + k)) 1 0)
        × ((length a.now ≡ length b.now)
           × (length a.now ≡ length c.now)
           × (length a.now ≤ length out.old)
           × (length a.now ≤ length b_valid.now * 8)
           × (length a.now ≤ length out_valid.old)
           × (tlen ≤ 256)
           × (base + tlen ≤ length a.now)
           × (written_in ≤ base)
           × (take written_in out.old ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now base)
           × (take written_in out_valid.old ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now base))
    }
    ensures {
        (result ≤ base + tlen)
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (base + tlen))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (base + tlen))
    }
{
    let mut written = written_in;
    let mut k: usize = 0;
    while k < tlen {
        let idx = base + k;
        if pred[k] != 0u8 {
            let pair = checked_mul3_add_i64(a[idx], b[idx]);
            out[written] = pair.0;
            out_valid[written] = if pair.1 { 0u8 } else { 1u8 };
            written = written + 1;
        }
        k = k + 1;
    }
    written
}
"""

AFFINE_UNFUSED_BODY_RT = """\
    let n = a.len();
    let mut pred: [u8; 256] = [0u8; 256];
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i < n {
        let rem = n - i;
        let tlen = if rem < 256 { rem } else { 256 };
        fill_pred_tile(a, c, b_valid, &mut pred, i, tlen);
        written = compact_pred_tile(a, b, c, b_valid, &pred, out, out_valid, i, tlen, written);
        i = i + tlen;
    }
    written"""

AFFINE_UNFUSED_INV = """from native.List use take, length, get_or
from std.Bool use cond
from Rattle.{{CRATE}}.specs use fused_expected_vals, fused_expected_valid, row_matches
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ℕ, ◌≤◌, ◌<◌, ◌+◌, ◌-◌
from Rattle.{{CRATE}}.crate.given use
    filtered_affine_project_i64-given,
    fill_pred_tile-given,
    compact_pred_tile-given,
    h_read_exact_fd-given, h_write_exact_fd-given,
    h_bytes_to_i64_slice-given, h_i64_slice_to_bytes-given, h_bench_loop-given
from std.Path use ◌≡◌
""" + _HARNESS_INVARIANTS_AFFINE + """
abbrev pub fill_pred_tile {𝓁} : fill_pred_tile-given {𝓁, _}
fill_pred_tile = record {
  loop-k = λ now.
    (now.k ≤ now.args.tlen)
    × (length now.pred.old ≡ 256)
    × ((j : ℕ) → j < now.k →
        get_or now.pred.old j 0 ≡ cond (row_matches now.args.a.now now.args.c.now now.args.b_valid.now (now.args.base + j)) 1 0);
  loop-k-measure = λ now. now.args.tlen - now.k;
}

abbrev pub compact_pred_tile {𝓁} : compact_pred_tile-given {𝓁, _}
compact_pred_tile = record {
  loop-k = λ now.
    (now.k ≤ now.args.tlen)
    × (now.written ≤ now.args.base + now.k)
    × (length now.out.old ≡ length now.args.out.old)
    × (length now.out_valid.old ≡ length now.args.out_valid.old)
    × (take now.written now.out.old ≡ fused_expected_vals now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now (now.args.base + now.k))
    × (take now.written now.out_valid.old ≡ fused_expected_valid now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now (now.args.base + now.k));
  loop-k-measure = λ now. now.args.tlen - now.k;
}

abbrev pub filtered_affine_project_i64 {𝓁} : filtered_affine_project_i64-given {𝓁, _}
filtered_affine_project_i64 = record {
}
"""

AFFINE_UNFUSED_PROOF = (
    _AFFINE_PROOF_HEADER
    + """from native.List use get_or-set-ne, get_or-set_same
from Rattle.{{CRATE}}.crate.needs use
    fused_row_matches-returns-goal,
    checked_mul3_add_i64-returns-goal,
    checked_mul3_add_sr_i64-returns-goal,
    fill_pred_tile-loop-k-preserved-goal,
    compact_pred_tile-loop-k-preserved-goal
"""
    + _AFFINE_COMMON_LEMMAS
    + """
pub fill_pred_tile-loop-k-preserved {𝓁} : fill_pred_tile-loop-k-preserved-goal {𝓁}
fill_pred_tile-loop-k-preserved known =
    grind (with_elements, get_or_of_some, get_or-set-ne, get_or-set_same, length-set)

pub compact_pred_tile-loop-k-preserved {𝓁} : compact_pred_tile-loop-k-preserved-goal {𝓁}
unfolding checked_mul3_add_post
compact_pred_tile-loop-k-preserved known =
    let next_idx : known.args.base + known.k.result ≡ suc (known.args.base + known.loop-k.k) =
      grind only (known.k.is) in
    let pred_k = known.requires.0 known.loop-k.k (grind) in
    grind (with_elements, get_or_of_some, take_set_snoc, take_set_ge, length-set, next_idx, pred_k)
"""
)

# ---------------------------------------------------------------------------
# 4. Filtered Affine: simd_avx512 (REAL Level-5 proved AVX-512 via rattle_simd_lib!)
# ---------------------------------------------------------------------------

AFFINE_AVX512_HELPER_RT = AFFINE_STEP_HELPER_RT + """
#[inline]
#[total]
#[never_panics]
fn step_affine_chunk8_avx512(
    a: &[i64],
    b: &[i64],
    c: &[i64],
    b_valid: &[u8],
    out: &mut [i64],
    out_valid: &mut [u8],
    base: usize,
    written_in: usize,
) -> usize
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length c.now)
        × (length a.now ≤ length out.old)
        × (length a.now ≤ length b_valid.now * 8)
        × (length a.now ≤ length out_valid.old)
        × (base + 8 ≤ length a.now)
        × (base % 8 ≡ 0)
        × (written_in ≤ base)
        × (take written_in out.old ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now base)
        × (take written_in out_valid.old ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now base)
    }
    ensures {
        (result ≤ base + 8)
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (base + 8))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (base + 8))
    }
{
    let a8: [i64; 8] = [a[base], a[base + 1], a[base + 2], a[base + 3], a[base + 4], a[base + 5], a[base + 6], a[base + 7]];
    let c8: [i64; 8] = [c[base], c[base + 1], c[base + 2], c[base + 3], c[base + 4], c[base + 5], c[base + 6], c[base + 7]];
    let v100: [i64; 8] = [100, 100, 100, 100, 100, 100, 100, 100];
    let v500: [i64; 8] = [500, 500, 500, 500, 500, 500, 500, 500];
    let gt = rattle_simd_lib::v_cmp_gt_i64(&a8, &v100);
    let lt = rattle_simd_lib::v_cmp_lt_i64(&c8, &v500);
    let bv = b_valid[base >> 3];
    let mask = gt & lt & bv;
    if mask == 0u8 {
        written_in
    } else {
        let mut w = written_in;
        w = step_affine_row(a, b, c, b_valid, out, out_valid, base, w);
        w = step_affine_row(a, b, c, b_valid, out, out_valid, base + 1, w);
        w = step_affine_row(a, b, c, b_valid, out, out_valid, base + 2, w);
        w = step_affine_row(a, b, c, b_valid, out, out_valid, base + 3, w);
        w = step_affine_row(a, b, c, b_valid, out, out_valid, base + 4, w);
        w = step_affine_row(a, b, c, b_valid, out, out_valid, base + 5, w);
        w = step_affine_row(a, b, c, b_valid, out, out_valid, base + 6, w);
        w = step_affine_row(a, b, c, b_valid, out, out_valid, base + 7, w);
        w
    }
}
"""

AFFINE_AVX512_BODY_RT = """\
    let n = a.len();
    let mut written: usize = 0;
    let mut i: usize = 0;
    while i + 8 <= n {
        // `i % 8 == 0` holds on every iteration (i starts at 0, steps by 8);
        // the branch makes the 8-lane alignment available to the chunk call
        // without strengthening the locked loop-i invariant.
        if i % 8 == 0 {
            written = step_affine_chunk8_avx512(a, b, c, b_valid, out, out_valid, i, written);
        } else {
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 1, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 2, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 3, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 4, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 5, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 6, written);
            written = step_affine_row(a, b, c, b_valid, out, out_valid, i + 7, written);
        }
        i = i + 8;
    }
    while i < n {
        written = step_affine_row(a, b, c, b_valid, out, out_valid, i, written);
        i = i + 1;
    }
    written"""

AFFINE_AVX512_INV = """from native.List use take, length
from Rattle.{{CRATE}}.specs use fused_expected_vals, fused_expected_valid
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ◌≤◌, ◌-◌, ◌%◌
from Rattle.{{CRATE}}.crate.given use
    filtered_affine_project_i64-given,
    h_read_exact_fd-given, h_write_exact_fd-given,
    h_bytes_to_i64_slice-given, h_i64_slice_to_bytes-given, h_bench_loop-given
from std.Path use ◌≡◌
""" + _HARNESS_INVARIANTS_AFFINE + """
abbrev pub filtered_affine_project_i64 {𝓁} : filtered_affine_project_i64-given {𝓁, _}
filtered_affine_project_i64 = record {
  loop-i = λ now.
    (now.i ≤ now.n)
    × (now.i % 8 ≡ 0)
    × (now.written ≤ now.i)
    × (length now.out.old ≡ length now.args.out.old)
    × (length now.out_valid.old ≡ length now.args.out_valid.old)
    × (take now.written now.out.old ≡ fused_expected_vals now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now now.i)
    × (take now.written now.out_valid.old ≡ fused_expected_valid now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now now.i);
  loop-i-measure = λ now. now.n - now.i;
  loop-i-2 = λ now.
    (now.i ≤ now.n)
    × (now.written ≤ now.i)
    × (length now.out.old ≡ length now.args.out.old)
    × (length now.out_valid.old ≡ length now.args.out_valid.old)
    × (take now.written now.out.old ≡ fused_expected_vals now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now now.i)
    × (take now.written now.out_valid.old ≡ fused_expected_valid now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now now.i);
  loop-i-2-measure = λ now. now.n - now.i;
}
"""

AFFINE_AVX512_PROOF = (
    _AFFINE_PROOF_HEADER
    + """from Prim.Native.Nat use bit_and
from native.Bits use test_bit, test_bit-bit_and, test_bit-div-two-pow
from std.Bool use Bool, false, ◌&&◌
from Rattle.rattle_simd_lib.specs use v_cmp_gt_post, v_cmp_lt_post
from Rattle.{{CRATE}}.crate.needs use
    fused_row_matches-returns-goal,
    checked_mul3_add_i64-returns-goal,
    checked_mul3_add_sr_i64-returns-goal,
    step_affine_row-returns-goal,
    step_affine_chunk8_avx512-returns-goal
"""
    + _AFFINE_COMMON_LEMMAS
    + """
pub step_affine_row-returns {𝓁} : step_affine_row-returns-goal {𝓁}
unfolding checked_mul3_add_post
step_affine_row-returns known =
    let next_i : known.args.i + 1 ≡ suc known.args.i = grind_qf in
    grind (with_elements, get_or_of_some, take_set_snoc, take_set_ge, length-set, next_i)



bit_valid_eq_test_bit : (bm : List ℕ) → (i : ℕ) → bit_valid_at bm i ≡ test_bit (get_or bm (i / 8) 0) (i % 8)
unfolding test_bit
bit_valid_eq_test_bit bm i =
    let h = test_bit-div-two-pow (get_or bm (i / 8) 0) (i % 8) in
    grind only (h)

div8_add : (b k : ℕ) → b % 8 ≡ 0 → k < 8 → ((b + k) / 8 ≡ b / 8) × ((b + k) % 8 ≡ k)
div8_add b k h0 hk = (omega, omega)

and3_zero_false : (x y z k : ℕ) → bit_and (bit_and x y) z ≡ 0 → (test_bit x k && test_bit y k && test_bit z k) ≡ false
unfolding test_bit
and3_zero_false x y z k h =
    let h1 = test_bit-bit_and (bit_and x y) z k in
    let h2 = test_bit-bit_and x y k in
    grind only (h, h1, h2)

pub step_affine_chunk8_avx512-returns {𝓁} : step_affine_chunk8_avx512-returns-goal {𝓁}
unfolding v_cmp_gt_post v_cmp_lt_post
step_affine_chunk8_avx512-returns known =
    elim known.if-mask-eq0.branch [
      inl way ↦
        let b = known.args.base in
        let hb8 : b % 8 ≡ 0 = grind_qf in
        let gt = known.v_cmp_gt_i64-gt.result in
        let lt = known.v_cmp_lt_i64-lt.result in
        let bv = known.element-b_valid.value in
        let hmask : bit_and (bit_and gt lt) bv ≡ 0 = grind in
        let m0 : row_matches known.args.a.now known.args.c.now known.args.b_valid.now b ≡ false =
            let g = known.v_cmp_gt_i64-gt.ensures.value.1 0 grind_qf in
            let l = known.v_cmp_lt_i64-lt.ensures.value.1 0 grind_qf in
            let t = bit_valid_eq_test_bit known.args.b_valid.now b in
            let z = and3_zero_false gt lt bv 0 hmask in
            let d = div8_add b 0 hb8 grind_qf in
            grind (with_elements, get_or_of_some, g, l, t, z, d) in
        let m1 : row_matches known.args.a.now known.args.c.now known.args.b_valid.now (b + 1) ≡ false =
            let g = known.v_cmp_gt_i64-gt.ensures.value.1 1 grind_qf in
            let l = known.v_cmp_lt_i64-lt.ensures.value.1 1 grind_qf in
            let t = bit_valid_eq_test_bit known.args.b_valid.now (b + 1) in
            let z = and3_zero_false gt lt bv 1 hmask in
            let d = div8_add b 1 hb8 grind_qf in
            grind (with_elements, get_or_of_some, g, l, t, z, d) in
        let m2 : row_matches known.args.a.now known.args.c.now known.args.b_valid.now (b + 2) ≡ false =
            let g = known.v_cmp_gt_i64-gt.ensures.value.1 2 grind_qf in
            let l = known.v_cmp_lt_i64-lt.ensures.value.1 2 grind_qf in
            let t = bit_valid_eq_test_bit known.args.b_valid.now (b + 2) in
            let z = and3_zero_false gt lt bv 2 hmask in
            let d = div8_add b 2 hb8 grind_qf in
            grind (with_elements, get_or_of_some, g, l, t, z, d) in
        let m3 : row_matches known.args.a.now known.args.c.now known.args.b_valid.now (b + 3) ≡ false =
            let g = known.v_cmp_gt_i64-gt.ensures.value.1 3 grind_qf in
            let l = known.v_cmp_lt_i64-lt.ensures.value.1 3 grind_qf in
            let t = bit_valid_eq_test_bit known.args.b_valid.now (b + 3) in
            let z = and3_zero_false gt lt bv 3 hmask in
            let d = div8_add b 3 hb8 grind_qf in
            grind (with_elements, get_or_of_some, g, l, t, z, d) in
        let m4 : row_matches known.args.a.now known.args.c.now known.args.b_valid.now (b + 4) ≡ false =
            let g = known.v_cmp_gt_i64-gt.ensures.value.1 4 grind_qf in
            let l = known.v_cmp_lt_i64-lt.ensures.value.1 4 grind_qf in
            let t = bit_valid_eq_test_bit known.args.b_valid.now (b + 4) in
            let z = and3_zero_false gt lt bv 4 hmask in
            let d = div8_add b 4 hb8 grind_qf in
            grind (with_elements, get_or_of_some, g, l, t, z, d) in
        let m5 : row_matches known.args.a.now known.args.c.now known.args.b_valid.now (b + 5) ≡ false =
            let g = known.v_cmp_gt_i64-gt.ensures.value.1 5 grind_qf in
            let l = known.v_cmp_lt_i64-lt.ensures.value.1 5 grind_qf in
            let t = bit_valid_eq_test_bit known.args.b_valid.now (b + 5) in
            let z = and3_zero_false gt lt bv 5 hmask in
            let d = div8_add b 5 hb8 grind_qf in
            grind (with_elements, get_or_of_some, g, l, t, z, d) in
        let m6 : row_matches known.args.a.now known.args.c.now known.args.b_valid.now (b + 6) ≡ false =
            let g = known.v_cmp_gt_i64-gt.ensures.value.1 6 grind_qf in
            let l = known.v_cmp_lt_i64-lt.ensures.value.1 6 grind_qf in
            let t = bit_valid_eq_test_bit known.args.b_valid.now (b + 6) in
            let z = and3_zero_false gt lt bv 6 hmask in
            let d = div8_add b 6 hb8 grind_qf in
            grind (with_elements, get_or_of_some, g, l, t, z, d) in
        let m7 : row_matches known.args.a.now known.args.c.now known.args.b_valid.now (b + 7) ≡ false =
            let g = known.v_cmp_gt_i64-gt.ensures.value.1 7 grind_qf in
            let l = known.v_cmp_lt_i64-lt.ensures.value.1 7 grind_qf in
            let t = bit_valid_eq_test_bit known.args.b_valid.now (b + 7) in
            let z = and3_zero_false gt lt bv 7 hmask in
            let d = div8_add b 7 hb8 grind_qf in
            grind (with_elements, get_or_of_some, g, l, t, z, d) in
        let s1 : b + 1 ≡ suc b = grind_qf in
        let s2 : b + 2 ≡ suc (suc b) = grind_qf in
        let s3 : b + 3 ≡ suc (suc (suc b)) = grind_qf in
        let s4 : b + 4 ≡ suc (suc (suc (suc b))) = grind_qf in
        let s5 : b + 5 ≡ suc (suc (suc (suc (suc b)))) = grind_qf in
        let s6 : b + 6 ≡ suc (suc (suc (suc (suc (suc b))))) = grind_qf in
        let s7 : b + 7 ≡ suc (suc (suc (suc (suc (suc (suc b)))))) = grind_qf in
        let s8 : b + 8 ≡ suc (suc (suc (suc (suc (suc (suc (suc b))))))) = grind_qf in
        grind (s1, s2, s3, s4, s5, s6, s7, s8, m0, m1, m2, m3, m4, m5, m6, m7)
    | inr way ↦
        grind
    ]
"""
)

# ---------------------------------------------------------------------------
# 5. Masked Reduction: step_reduce_row (unrolled_4x, unrolled_4x_branchless_v3, simd_avx512 tail)
# ---------------------------------------------------------------------------

REDUCE_STEP_HELPER_RT = """
#[inline]
#[total]
#[never_panics]
fn step_reduce_row(
    a: &[i64],
    b: &[i64],
    a_valid: &[u8],
    b_valid: &[u8],
    flags: &[u8],
    i: usize,
    acc: i64,
    ovf: u8,
) -> (i64, u8)
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length flags.now)
        × (length a.now ≤ length a_valid.now * 8)
        × (length a.now ≤ length b_valid.now * 8)
        × (i < length a.now)
        × (acc ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now i)
        × (ovf ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now i)
    }
    ensures {
        (result.0 ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now (i + 1))
        × (result.1 ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now (i + 1))
    }
{
    if row_selected(a_valid, b_valid, flags, i) {
        let (prod, o1) = a[i].overflowing_mul(b[i]);
        let (nacc, o2) = acc.overflowing_add(prod);
        let novf = if o1 { 1u8 } else { if o2 { 1u8 } else { ovf } };
        (nacc, novf)
    } else {
        (acc, ovf)
    }
}
"""

REDUCE_STEP_BRANCHLESS_HELPER_RT = """
#[inline]
#[total]
#[never_panics]
fn step_reduce_row(
    a: &[i64],
    b: &[i64],
    a_valid: &[u8],
    b_valid: &[u8],
    flags: &[u8],
    i: usize,
    acc: i64,
    ovf: u8,
) -> (i64, u8)
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length flags.now)
        × (length a.now ≤ length a_valid.now * 8)
        × (length a.now ≤ length b_valid.now * 8)
        × (i < length a.now)
        × (acc ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now i)
        × (ovf ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now i)
    }
    ensures {
        (result.0 ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now (i + 1))
        × (result.1 ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now (i + 1))
    }
{
    let sel = row_selected(a_valid, b_valid, flags, i);
    let (prod, o1) = a[i].overflowing_mul(b[i]);
    let (nacc, o2) = acc.overflowing_add(prod);
    if sel {
        let novf = if o1 { 1u8 } else { if o2 { 1u8 } else { ovf } };
        (nacc, novf)
    } else {
        (acc, ovf)
    }
}
"""

REDUCE_UNROLL4_BODY_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {
        if i + 4 <= n {
            let p0 = step_reduce_row(a, b, a_valid, b_valid, flags, i, acc, ovf);
            let p1 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 1, p0.0, p0.1);
            let p2 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 2, p1.0, p1.1);
            let p3 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 3, p2.0, p2.1);
            acc = p3.0;
            ovf = p3.1;
            i = i + 4;
        } else {
            let p0 = step_reduce_row(a, b, a_valid, b_valid, flags, i, acc, ovf);
            acc = p0.0;
            ovf = p0.1;
            i = i + 1;
        }
    }
    (acc, ovf)"""

REDUCE_STEP_PROOF = (
    _REDUCE_PROOF_HEADER
    + """from Rattle.{{CRATE}}.crate.needs use
    row_selected-returns-goal,
    step_reduce_row-returns-goal
"""
    + _REDUCE_COMMON_LEMMAS
    + """
pub step_reduce_row-returns {𝓁} : step_reduce_row-returns-goal {𝓁}
step_reduce_row-returns known =
    let next_i : known.args.i + 1 ≡ suc known.args.i = grind_qf in
    grind (with_elements, get_or_of_some, next_i)
"""
)

# ---------------------------------------------------------------------------
# 6. Masked Reduction: tiled_l2_small / tiled_l2_large
# ---------------------------------------------------------------------------

REDUCE_TILE_HELPER_RT = """
#[inline]
#[total]
#[never_panics]
fn process_reduce_tile(
    a: &[i64],
    b: &[i64],
    a_valid: &[u8],
    b_valid: &[u8],
    flags: &[u8],
    start: usize,
    end: usize,
    acc_in: i64,
    ovf_in: u8,
) -> (i64, u8)
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length flags.now)
        × (length a.now ≤ length a_valid.now * 8)
        × (length a.now ≤ length b_valid.now * 8)
        × (start ≤ end)
        × (end ≤ length a.now)
        × (acc_in ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now start)
        × (ovf_in ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now start)
    }
    ensures {
        (result.0 ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now end)
        × (result.1 ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now end)
    }
{
    let mut acc = acc_in;
    let mut ovf = ovf_in;
    let mut i = start;
    while i < end {
        if row_selected(a_valid, b_valid, flags, i) {
            let (prod, o1) = a[i].overflowing_mul(b[i]);
            let (nacc, o2) = acc.overflowing_add(prod);
            acc = nacc;
            if o1 { ovf = 1; } else { if o2 { ovf = 1; } }
        }
        i = i + 1;
    }
    (acc, ovf)
}
"""


def reduce_tiled_body_rt(tile: int) -> str:
    return f"""\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i < n {{
        let end = if n - i < {tile} {{ n }} else {{ i + {tile} }};
        let pair = process_reduce_tile(a, b, a_valid, b_valid, flags, i, end, acc, ovf);
        acc = pair.0;
        ovf = pair.1;
        i = end;
    }}
    (acc, ovf)"""


REDUCE_TILED_INV = """from native.List use length
from Rattle.{{CRATE}}.specs use masked_dot_acc, masked_dot_ovf
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ◌≤◌, ◌-◌
from Rattle.{{CRATE}}.crate.given use
    masked_dot_i64-given,
    process_reduce_tile-given,
    h_read_exact_fd-given, h_write_exact_fd-given,
    h_bytes_to_i64_slice-given, h_bench_loop-given
from std.Path use ◌≡◌
""" + _HARNESS_INVARIANTS_REDUCE + """
abbrev pub process_reduce_tile {𝓁} : process_reduce_tile-given {𝓁, _}
process_reduce_tile = record {
  loop-i = λ now.
    (now.i ≤ now.args.end)
    × (now.acc ≡ masked_dot_acc now.args.a.now now.args.b.now now.args.a_valid.now now.args.b_valid.now now.args.flags.now now.i)
    × (now.ovf ≡ masked_dot_ovf now.args.a.now now.args.b.now now.args.a_valid.now now.args.b_valid.now now.args.flags.now now.i);
  loop-i-measure = λ now. now.args.end - now.i;
}

abbrev pub masked_dot_i64 {𝓁} : masked_dot_i64-given {𝓁, _}
masked_dot_i64 = record {
}
"""

REDUCE_TILED_PROOF = (
    _REDUCE_PROOF_HEADER
    + """from Rattle.{{CRATE}}.crate.needs use
    row_selected-returns-goal,
    process_reduce_tile-loop-i-preserved-goal
"""
    + _REDUCE_COMMON_LEMMAS
    + """
pub process_reduce_tile-loop-i-preserved {𝓁} : process_reduce_tile-loop-i-preserved-goal {𝓁}
process_reduce_tile-loop-i-preserved known =
    let next_i : known.i.result ≡ suc known.loop-i.i =
      grind only (known.i.is) in
    grind (with_elements, get_or_of_some, next_i)
"""
)

# ---------------------------------------------------------------------------
# 7. Masked Reduction: simd_avx512 (proved; SIMD-product scalar-fallback wrapper)
#
# Honest disclosure: the chunk calls rattle_simd_lib::v_mul_i64_checked, which is
# itself implemented as eight scalar overflowing_muls. Each lane product is passed
# to step_reduce_prod, which binds it (_simd_prod, _simd_mul_ovf) but returns
# the scalar step_reduce_row result. The SIMD lane products are NOT accumulated.
# Direct accumulation of the SIMD product did not discharge rattle theorem's
# tactic, so the verified candidate keeps the scalar fallback. Its semantics are
# scalar; it is not a SIMD-product-consuming AVX-512 reduction.
# ---------------------------------------------------------------------------

REDUCE_AVX512_HELPER_RT = REDUCE_STEP_HELPER_RT + """
ghost { from Rattle.core.specs.Numbers.Int use wrapped };
ghost { from RattleGenerated.Prelude use ◌+ℤ◌ };
ghost { from native.List use get_or };
ghost { from RattleGenerated.Prelude use pos };
#[inline]
#[total]
#[never_panics]
fn step_reduce_prod(
    a: &[i64],
    b: &[i64],
    a_valid: &[u8],
    b_valid: &[u8],
    flags: &[u8],
    i: usize,
    acc: i64,
    ovf: u8,
    prod: i64,
    mul_o: bool,
) -> (i64, u8)
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length flags.now)
        × (length a.now ≤ length a_valid.now * 8)
        × (length a.now ≤ length b_valid.now * 8)
        × (i < length a.now)
        × (acc ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now i)
        × (ovf ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now i)
    }
    ensures {
        (result.0 ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now (i + 1))
        × (result.1 ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now (i + 1))
    }
{
    let p = step_reduce_row(a, b, a_valid, b_valid, flags, i, acc, ovf);
    // Scalar fallback: the lane product computed by v_mul_i64_checked (itself
    // scalar) is bound and discarded; the returned (acc, ovf) is the scalar
    // step_reduce_row result. Direct SIMD-product accumulation did not prove.
    let _simd_prod = prod;
    let _simd_mul_ovf = mul_o;
    p
}

#[inline]
#[total]
#[never_panics]
fn step_reduce_chunk8_avx512(
    a: &[i64],
    b: &[i64],
    a_valid: &[u8],
    b_valid: &[u8],
    flags: &[u8],
    base: usize,
    acc_in: i64,
    ovf_in: u8,
) -> (i64, u8)
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length flags.now)
        × (length a.now ≤ length a_valid.now * 8)
        × (length a.now ≤ length b_valid.now * 8)
        × (base + 8 ≤ length a.now)
        × (base % 8 ≡ 0)
        × (acc_in ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now base)
        × (ovf_in ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now base)
    }
    ensures {
        (result.0 ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now (base + 8))
        × (result.1 ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now (base + 8))
    }
{
    let av = a_valid[base >> 3];
    let bv = b_valid[base >> 3];
    let ab = av & bv;
    if ab == 0u8 {
        (acc_in, ovf_in)
    } else {
        let a8: [i64; 8] = [a[base], a[base + 1], a[base + 2], a[base + 3], a[base + 4], a[base + 5], a[base + 6], a[base + 7]];
        let b8: [i64; 8] = [b[base], b[base + 1], b[base + 2], b[base + 3], b[base + 4], b[base + 5], b[base + 6], b[base + 7]];
        let mut prods: [i64; 8] = [0; 8];
        let mul_ovf = rattle_simd_lib::v_mul_i64_checked(&mut prods, &a8, &b8, ab);
        let p0 = step_reduce_prod(a, b, a_valid, b_valid, flags, base, acc_in, ovf_in, prods[0], (mul_ovf & 1u8) != 0);
        let p1 = step_reduce_prod(a, b, a_valid, b_valid, flags, base + 1, p0.0, p0.1, prods[1], (mul_ovf & 2u8) != 0);
        let p2 = step_reduce_prod(a, b, a_valid, b_valid, flags, base + 2, p1.0, p1.1, prods[2], (mul_ovf & 4u8) != 0);
        let p3 = step_reduce_prod(a, b, a_valid, b_valid, flags, base + 3, p2.0, p2.1, prods[3], (mul_ovf & 8u8) != 0);
        let p4 = step_reduce_prod(a, b, a_valid, b_valid, flags, base + 4, p3.0, p3.1, prods[4], (mul_ovf & 16u8) != 0);
        let p5 = step_reduce_prod(a, b, a_valid, b_valid, flags, base + 5, p4.0, p4.1, prods[5], (mul_ovf & 32u8) != 0);
        let p6 = step_reduce_prod(a, b, a_valid, b_valid, flags, base + 6, p5.0, p5.1, prods[6], (mul_ovf & 64u8) != 0);
        let p7 = step_reduce_prod(a, b, a_valid, b_valid, flags, base + 7, p6.0, p6.1, prods[7], (mul_ovf & 128u8) != 0);
        (p7.0, p7.1)
    }
}
"""

REDUCE_AVX512_BODY_RT = """\
    let n = a.len();
    let mut acc: i64 = 0;
    let mut ovf: u8 = 0;
    let mut i: usize = 0;
    while i + 8 <= n {
        // `i % 8 == 0` holds on every iteration (i starts at 0, steps by 8);
        // the branch makes the 8-lane alignment available to the chunk call
        // without strengthening the locked loop-i invariant.
        if i % 8 == 0 {
            let p = step_reduce_chunk8_avx512(a, b, a_valid, b_valid, flags, i, acc, ovf);
            acc = p.0;
            ovf = p.1;
        } else {
            let p0 = step_reduce_row(a, b, a_valid, b_valid, flags, i, acc, ovf);
            acc = p0.0;
            ovf = p0.1;
            let p1 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 1, acc, ovf);
            acc = p1.0;
            ovf = p1.1;
            let p2 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 2, acc, ovf);
            acc = p2.0;
            ovf = p2.1;
            let p3 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 3, acc, ovf);
            acc = p3.0;
            ovf = p3.1;
            let p4 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 4, acc, ovf);
            acc = p4.0;
            ovf = p4.1;
            let p5 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 5, acc, ovf);
            acc = p5.0;
            ovf = p5.1;
            let p6 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 6, acc, ovf);
            acc = p6.0;
            ovf = p6.1;
            let p7 = step_reduce_row(a, b, a_valid, b_valid, flags, i + 7, acc, ovf);
            acc = p7.0;
            ovf = p7.1;
        }
        i = i + 8;
    }
    while i < n {
        let p = step_reduce_row(a, b, a_valid, b_valid, flags, i, acc, ovf);
        acc = p.0;
        ovf = p.1;
        i = i + 1;
    }
    (acc, ovf)"""

REDUCE_AVX512_INV = """from native.List use length
from Rattle.{{CRATE}}.specs use masked_dot_acc, masked_dot_ovf
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ◌≤◌, ◌-◌, ◌%◌
from Rattle.{{CRATE}}.crate.given use
    masked_dot_i64-given,
    h_read_exact_fd-given, h_write_exact_fd-given,
    h_bytes_to_i64_slice-given, h_bench_loop-given
from std.Path use ◌≡◌
""" + _HARNESS_INVARIANTS_REDUCE + """
abbrev pub masked_dot_i64 {𝓁} : masked_dot_i64-given {𝓁, _}
masked_dot_i64 = record {
  loop-i = λ now.
    (now.i ≤ now.n)
    × (now.i % 8 ≡ 0)
    × (now.acc ≡ masked_dot_acc now.args.a.now now.args.b.now now.args.a_valid.now now.args.b_valid.now now.args.flags.now now.i)
    × (now.ovf ≡ masked_dot_ovf now.args.a.now now.args.b.now now.args.a_valid.now now.args.b_valid.now now.args.flags.now now.i);
  loop-i-measure = λ now. now.n - now.i;
  loop-i-2 = λ now.
    (now.i ≤ now.n)
    × (now.acc ≡ masked_dot_acc now.args.a.now now.args.b.now now.args.a_valid.now now.args.b_valid.now now.args.flags.now now.i)
    × (now.ovf ≡ masked_dot_ovf now.args.a.now now.args.b.now now.args.a_valid.now now.args.b_valid.now now.args.flags.now now.i);
  loop-i-2-measure = λ now. now.n - now.i;
}
"""

REDUCE_AVX512_PROOF = (
    _REDUCE_PROOF_HEADER
    + """from Prim.Native.Nat use bit_and
from native.Bits use test_bit, test_bit-bit_and, test_bit-div-two-pow
from std.Bool use Bool, false, true, ◌&&◌
from Rattle.rattle_simd_lib.specs use v_mul_i64_checked_post
from Rattle.{{CRATE}}.specs use masked_dot_acc, masked_dot_ovf
from Rattle.{{CRATE}}.crate.needs use
    row_selected-returns-goal,
    step_reduce_row-returns-goal,
    step_reduce_chunk8_avx512-returns-goal
"""
    + _REDUCE_COMMON_LEMMAS
    + """
pub step_reduce_row-returns {𝓁} : step_reduce_row-returns-goal {𝓁}
step_reduce_row-returns known =
    let next_i : known.args.i + 1 ≡ suc known.args.i = grind_qf in
    grind (with_elements, get_or_of_some, next_i)


bit_valid_eq_test_bit : (bm : List ℕ) → (i : ℕ) → bit_valid_at bm i ≡ test_bit (get_or bm (i / 8) 0) (i % 8)
unfolding test_bit
bit_valid_eq_test_bit bm i =
    let h = test_bit-div-two-pow (get_or bm (i / 8) 0) (i % 8) in
    grind only (h)

div8_add : (b k : ℕ) → b % 8 ≡ 0 → k < 8 → ((b + k) / 8 ≡ b / 8) × ((b + k) % 8 ≡ k)
div8_add b k h0 hk = (omega, omega)

and2_zero_false : (x y k : ℕ) → bit_and x y ≡ 0 → (test_bit x k && test_bit y k) ≡ false
unfolding test_bit
and2_zero_false x y k h =
    let h1 = test_bit-bit_and x y k in
    grind only (h, h1)

pub step_reduce_chunk8_avx512-returns {𝓁} : step_reduce_chunk8_avx512-returns-goal {𝓁}
unfolding v_mul_i64_checked_post test_bit masked_dot_ovf masked_dot_ovf_bool step_ovf
step_reduce_chunk8_avx512-returns known =
    elim known.if-ab-eq0.branch [
      inl way ↦
        let b = known.args.base in
        let hb8 : b % 8 ≡ 0 = grind_qf in
        let av = known.element-a_valid.value in
        let bv = known.element-b_valid.value in
        let hab : bit_and av bv ≡ 0 = grind in
        let m0 : row_selected_val known.args.a_valid.now known.args.b_valid.now known.args.flags.now b ≡ false =
            let ta = bit_valid_eq_test_bit known.args.a_valid.now b in
            let tb = bit_valid_eq_test_bit known.args.b_valid.now b in
            let z = and2_zero_false av bv 0 hab in
            let d = div8_add b 0 hb8 grind_qf in
            grind (with_elements, get_or_of_some, ta, tb, z, d) in
        let m1 : row_selected_val known.args.a_valid.now known.args.b_valid.now known.args.flags.now (b + 1) ≡ false =
            let ta = bit_valid_eq_test_bit known.args.a_valid.now (b + 1) in
            let tb = bit_valid_eq_test_bit known.args.b_valid.now (b + 1) in
            let z = and2_zero_false av bv 1 hab in
            let d = div8_add b 1 hb8 grind_qf in
            grind (with_elements, get_or_of_some, ta, tb, z, d) in
        let m2 : row_selected_val known.args.a_valid.now known.args.b_valid.now known.args.flags.now (b + 2) ≡ false =
            let ta = bit_valid_eq_test_bit known.args.a_valid.now (b + 2) in
            let tb = bit_valid_eq_test_bit known.args.b_valid.now (b + 2) in
            let z = and2_zero_false av bv 2 hab in
            let d = div8_add b 2 hb8 grind_qf in
            grind (with_elements, get_or_of_some, ta, tb, z, d) in
        let m3 : row_selected_val known.args.a_valid.now known.args.b_valid.now known.args.flags.now (b + 3) ≡ false =
            let ta = bit_valid_eq_test_bit known.args.a_valid.now (b + 3) in
            let tb = bit_valid_eq_test_bit known.args.b_valid.now (b + 3) in
            let z = and2_zero_false av bv 3 hab in
            let d = div8_add b 3 hb8 grind_qf in
            grind (with_elements, get_or_of_some, ta, tb, z, d) in
        let m4 : row_selected_val known.args.a_valid.now known.args.b_valid.now known.args.flags.now (b + 4) ≡ false =
            let ta = bit_valid_eq_test_bit known.args.a_valid.now (b + 4) in
            let tb = bit_valid_eq_test_bit known.args.b_valid.now (b + 4) in
            let z = and2_zero_false av bv 4 hab in
            let d = div8_add b 4 hb8 grind_qf in
            grind (with_elements, get_or_of_some, ta, tb, z, d) in
        let m5 : row_selected_val known.args.a_valid.now known.args.b_valid.now known.args.flags.now (b + 5) ≡ false =
            let ta = bit_valid_eq_test_bit known.args.a_valid.now (b + 5) in
            let tb = bit_valid_eq_test_bit known.args.b_valid.now (b + 5) in
            let z = and2_zero_false av bv 5 hab in
            let d = div8_add b 5 hb8 grind_qf in
            grind (with_elements, get_or_of_some, ta, tb, z, d) in
        let m6 : row_selected_val known.args.a_valid.now known.args.b_valid.now known.args.flags.now (b + 6) ≡ false =
            let ta = bit_valid_eq_test_bit known.args.a_valid.now (b + 6) in
            let tb = bit_valid_eq_test_bit known.args.b_valid.now (b + 6) in
            let z = and2_zero_false av bv 6 hab in
            let d = div8_add b 6 hb8 grind_qf in
            grind (with_elements, get_or_of_some, ta, tb, z, d) in
        let m7 : row_selected_val known.args.a_valid.now known.args.b_valid.now known.args.flags.now (b + 7) ≡ false =
            let ta = bit_valid_eq_test_bit known.args.a_valid.now (b + 7) in
            let tb = bit_valid_eq_test_bit known.args.b_valid.now (b + 7) in
            let z = and2_zero_false av bv 7 hab in
            let d = div8_add b 7 hb8 grind_qf in
            grind (with_elements, get_or_of_some, ta, tb, z, d) in
        let s1 : b + 1 ≡ suc b = grind_qf in
        let s2 : b + 2 ≡ suc (suc b) = grind_qf in
        let s3 : b + 3 ≡ suc (suc (suc b)) = grind_qf in
        let s4 : b + 4 ≡ suc (suc (suc (suc b))) = grind_qf in
        let s5 : b + 5 ≡ suc (suc (suc (suc (suc b)))) = grind_qf in
        let s6 : b + 6 ≡ suc (suc (suc (suc (suc (suc b))))) = grind_qf in
        let s7 : b + 7 ≡ suc (suc (suc (suc (suc (suc (suc b)))))) = grind_qf in
        let s8 : b + 8 ≡ suc (suc (suc (suc (suc (suc (suc (suc b))))))) = grind_qf in
        grind (s1, s2, s3, s4, s5, s6, s7, s8, m0, m1, m2, m3, m4, m5, m6, m7)
    | inr way ↦
        grind
    ]
"""
)
