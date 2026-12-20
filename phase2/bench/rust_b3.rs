#[no_mangle]
pub unsafe extern "C" fn rust_fused_filter_project(
    a_ptr: *const i64,
    b_ptr: *const i64,
    c_ptr: *const i64,
    bv_ptr: *const u8,
    out_ptr: *mut i64,
    n: usize,
) -> usize {
    let a = core::slice::from_raw_parts(a_ptr, n);
    let b = core::slice::from_raw_parts(b_ptr, n);
    let c = core::slice::from_raw_parts(c_ptr, n);
    let bv = core::slice::from_raw_parts(bv_ptr, (n + 7) >> 3);
    let out = core::slice::from_raw_parts_mut(out_ptr, n);
    let mut written: usize = 0;
    for i in 0..n {
        let ai = *a.get_unchecked(i);
        let ci = *c.get_unchecked(i);
        if ai > 100 && ci < 500 {
            if ((*bv.get_unchecked(i >> 3) >> (i & 7)) & 1) != 0 {
                *out.get_unchecked_mut(written) = ai.wrapping_mul(3).wrapping_add(*b.get_unchecked(i));
                written += 1;
            }
        }
    }
    written
}
