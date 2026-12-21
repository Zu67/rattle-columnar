use std::ffi::CString;
use std::io::Read;
use std::ptr;
use std::sync::OnceLock;

use flate2::read::ZlibDecoder;
use libc::{c_int, c_void, size_t};

type LdZlib = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    size_t,
    *mut c_void,
    size_t,
    *mut size_t,
) -> c_int;
type ZngUncompress = unsafe extern "C" fn(*mut u8, *mut u64, *const u8, u64) -> c_int;

struct LdState {
    dec: usize,
    zlib: LdZlib,
}
unsafe impl Send for LdState {}
unsafe impl Sync for LdState {}

struct InflateFns {
    ld: Option<LdState>,
    zng: Option<ZngUncompress>,
}

unsafe fn dlsym_fn<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let s = libc::dlsym(handle, c.as_ptr());
    if s.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&s))
    }
}

fn load() -> &'static InflateFns {
    static FNS: OnceLock<InflateFns> = OnceLock::new();
    FNS.get_or_init(|| {
        let mut ld = None;
        for name in ["libdeflate.so.0", "libdeflate.so"] {
            let c = CString::new(name).unwrap();
            unsafe {
                let h = libc::dlopen(c.as_ptr(), libc::RTLD_LAZY);
                if h.is_null() {
                    continue;
                }
                let alloc: Option<unsafe extern "C" fn() -> *mut c_void> =
                    dlsym_fn(h, "libdeflate_alloc_decompressor");
                let zlib: Option<LdZlib> = dlsym_fn(h, "libdeflate_zlib_decompress");
                if let (Some(alloc), Some(zlib)) = (alloc, zlib) {
                    let dec = alloc();
                    if !dec.is_null() {
                        ld = Some(LdState {
                            dec: dec as usize,
                            zlib,
                        });
                        break;
                    }
                }
            }
        }
        let mut zng = None;
        for name in ["libz-ng.so.2", "libz-ng.so"] {
            let c = CString::new(name).unwrap();
            unsafe {
                let h = libc::dlopen(c.as_ptr(), libc::RTLD_LAZY);
                if h.is_null() {
                    continue;
                }
                zng = dlsym_fn::<ZngUncompress>(h, "zng_uncompress")
                    .or_else(|| dlsym_fn::<ZngUncompress>(h, "uncompress"));
                if zng.is_some() {
                    break;
                }
            }
        }
        InflateFns { ld, zng }
    })
}

pub fn has(name: &str) -> bool {
    match name {
        "zlib" => true,
        "libdeflate" => load().ld.is_some(),
        "zlib-ng" => load().zng.is_some(),
        _ => false,
    }
}

pub fn auto_name() -> &'static str {
    if load().ld.is_some() {
        "libdeflate"
    } else if load().zng.is_some() {
        "zlib-ng"
    } else {
        "zlib"
    }
}

pub fn inflate_page(name: &str, src: &[u8], dst: &mut [u8]) -> Result<(), ()> {
    let name = if name == "auto" { auto_name() } else { name };
    match name {
        "libdeflate" => {
            let st = load().ld.as_ref().ok_or(())?;
            let mut actual: size_t = 0;
            let rc = unsafe {
                (st.zlib)(
                    st.dec as *mut c_void,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    dst.as_mut_ptr() as *mut c_void,
                    dst.len(),
                    &mut actual,
                )
            };
            if rc == 0 && actual == dst.len() {
                Ok(())
            } else {
                Err(())
            }
        }
        "zlib-ng" => {
            let f = load().zng.ok_or(())?;
            let mut got = dst.len() as u64;
            let rc = unsafe { f(dst.as_mut_ptr(), &mut got, src.as_ptr(), src.len() as u64) };
            if rc == 0 && got == dst.len() as u64 {
                Ok(())
            } else {
                Err(())
            }
        }
        _ => {
            let mut d = ZlibDecoder::new(src);
            d.read_exact(dst).map_err(|_| ())?;
            let _ = ptr::null::<u8>();
            Ok(())
        }
    }
}
