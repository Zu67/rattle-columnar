"""Canonical locked requires/ensures text that every candidate kernel must embed.

Sourced from the immutable spec.rt files. The verifier hashes this against
contract.txt after SpecLock verification; generators copy it verbatim and
cannot edit spec files.
"""

from __future__ import annotations

AFFINE_KERNEL_HEADER = '''#[total]
#[never_panics]
pub fn filtered_affine_project_i64(
    a: &[i64],
    b: &[i64],
    c: &[i64],
    b_valid: &[u8],
    out: &mut [i64],
    out_valid: &mut [u8],
) -> usize
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length c.now)
        × (length a.now ≤ length out.old)
        × (length a.now ≤ length b_valid.now * 8)
        × (length a.now ≤ length out_valid.old)
    }
    ensures {
        (result ≡ length (specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now)))
        × (length out.new ≡ length out.old)
        × (length out_valid.new ≡ length out_valid.old)
        × (take result out.new ≡ specs.fused_expected_vals a.now b.now c.now b_valid.now (length a.now))
        × (take result out_valid.new ≡ specs.fused_expected_valid a.now b.now c.now b_valid.now (length a.now))
    }
'''

REDUCE_KERNEL_HEADER = '''#[total]
#[never_panics]
pub fn masked_dot_i64(
    a: &[i64],
    b: &[i64],
    a_valid: &[u8],
    b_valid: &[u8],
    flags: &[u8],
) -> (i64, u8)
    requires {
        (length a.now ≡ length b.now)
        × (length a.now ≡ length flags.now)
        × (length a.now ≤ length a_valid.now * 8)
        × (length a.now ≤ length b_valid.now * 8)
    }
    ensures {
        (result.0 ≡ specs.masked_dot_acc a.now b.now a_valid.now b_valid.now flags.now (length a.now))
        × (result.1 ≡ specs.masked_dot_ovf a.now b.now a_valid.now b_valid.now flags.now (length a.now))
    }
'''

AFFINE_HELPERS_RT = '''ghost { from native.List use get_elem?, take };
ghost { from std.Path use ◌≡◌ };

#[inline]
#[total]
#[never_panics]
pub fn bitmap_is_valid(bitmap: &[u8], idx: usize) -> bool
    requires { (idx / 8) < length bitmap.now }
    ensures {
        elim (get_elem? bitmap.now (idx / 8)) [
            Some byte ↦ elim result [
                true  ↦ (byte / (2 ^ (idx % 8))) % 2 ≡ 1
              | false ↦ (byte / (2 ^ (idx % 8))) % 2 ≡ 0
            ]
          | None ↦ ⊥
        ]
    }
{
    let byte = bitmap[idx >> 3];
    ((byte >> (idx % 8)) % 2) != 0
}

#[inline]
#[total]
#[never_panics]
fn fused_row_matches(ai: i64, ci: i64, b_valid: &[u8], i: usize) -> bool
    requires { (i / 8) < length b_valid.now }
    ensures { result ≡ specs.row_matches_val ai ci b_valid.now i }
{
    if ai > 100 && ci < 500 {
        bitmap_is_valid(b_valid, i)
    } else {
        false
    }
}

#[inline]
#[total]
#[never_panics]
fn checked_mul3_add_i64(ai: i64, bi: i64) -> (i64, bool)
    ensures { specs.checked_mul3_add_post ai bi result.0 result.1 }
{
    let (t, o1) = ai.overflowing_mul(3);
    let (r, o2) = t.overflowing_add(bi);
    if o1 {
        (r, true)
    } else {
        (r, o2)
    }
}

#[inline]
#[total]
#[never_panics]
fn checked_mul3_add_sr_i64(ai: i64, bi: i64) -> (i64, bool)
    ensures { specs.checked_mul3_add_post ai bi result.0 result.1 }
{
    let (t, o1) = ai.overflowing_add(ai);
    let (t2, o2) = t.overflowing_add(ai);
    let (r, o3) = t2.overflowing_add(bi);
    if o1 {
        (r, true)
    } else {
        if o2 {
            (r, true)
        } else {
            (r, o3)
        }
    }
}
'''

REDUCE_HELPERS_RT = '''ghost { from native.List use get_elem? };
ghost { from std.Path use ◌≡◌ };

#[inline]
#[total]
#[never_panics]
pub fn bitmap_is_valid(bitmap: &[u8], idx: usize) -> bool
    requires { (idx / 8) < length bitmap.now }
    ensures {
        elim (get_elem? bitmap.now (idx / 8)) [
            Some byte ↦ elim result [
                true  ↦ (byte / (2 ^ (idx % 8))) % 2 ≡ 1
              | false ↦ (byte / (2 ^ (idx % 8))) % 2 ≡ 0
            ]
          | None ↦ ⊥
        ]
    }
{
    let byte = bitmap[idx >> 3];
    ((byte >> (idx % 8)) % 2) != 0
}

#[inline]
#[total]
#[never_panics]
fn row_selected(a_valid: &[u8], b_valid: &[u8], flags: &[u8], i: usize) -> bool
    requires {
        ((i / 8) < length a_valid.now)
        × ((i / 8) < length b_valid.now)
        × (i < length flags.now)
    }
    ensures { result ≡ specs.row_selected_val a_valid.now b_valid.now flags.now i }
{
    if (flags[i] % 2u8) != 0 {
        if bitmap_is_valid(a_valid, i) {
            bitmap_is_valid(b_valid, i)
        } else {
            false
        }
    } else {
        false
    }
}
'''

CRATE_PRELUDE = "#![never_panics]\n"
