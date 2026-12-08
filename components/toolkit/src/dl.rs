//! Loading a shared library named by a tool table and looking up its functions: the one place the tool side touches the dynamic
//! loader. A library is opened and never closed: its functions may be called again for the life of the process.
use std::ffi::{c_char, c_int, c_void, CString};
use std::mem::{size_of, transmute_copy};
use std::path::{Path, PathBuf};

/// The loader's "bind every symbol now" flag, the same value on Linux and macOS.
const RTLD_NOW: c_int = 2;

/// The record `dladdr(3)` fills: the file a symbol was loaded from and the symbol it found.
#[repr(C)]
struct DlInfo {
    /// The path of the shared object that holds the address.
    file: *const c_char,
    /// The base address the object is loaded at.
    base: *mut c_void,
    /// The name of the nearest symbol, or null.
    symbol: *const c_char,
    /// The address of that symbol.
    symbol_address: *mut c_void,
}

extern "C" {
    /// The `dladdr(3)` of glibc and macOS.
    fn dladdr(address: *const c_void, info: *mut DlInfo) -> c_int;
    /// POSIX `dlopen(3)`.
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    /// POSIX `dlsym(3)`.
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// An opened shared library.
#[derive(Debug)]
pub struct Library {
    /// The loader's handle.
    handle: *mut c_void,
    /// The name it was opened by.
    pub name: String,
}

/// The `nvidia/<package>/lib` folders of the vendor wheels installed beside the library file `own`: the folder holding `own` has a
/// parent (the site-packages of a wheel install), and a vendor wheel puts its libraries in `<parent>/nvidia/<package>/lib`. The
/// packages come in sorted order, so there is no table to keep; a parent without `nvidia` (a source build) gives none.
fn wheel_folders_beside(own: &Path) -> Vec<PathBuf> {
    let Some(nvidia) = own
        .parent()
        .and_then(Path::parent)
        .map(|parent| parent.join("nvidia"))
    else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(nvidia) else {
        return Vec::new();
    };
    let mut folders: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|package| package.path().join("lib"))
        .filter(|lib| lib.is_dir())
        .collect();
    folders.sort();
    folders
}

/// The file of the library this code was loaded from, through the address of one of its own functions; `None` when the loader cannot
/// say.
fn own_file() -> Option<PathBuf> {
    let mut info = DlInfo {
        file: std::ptr::null(),
        base: std::ptr::null_mut(),
        symbol: std::ptr::null(),
        symbol_address: std::ptr::null_mut(),
    };
    let anchor = own_file as fn() -> Option<PathBuf> as *const c_void;
    // SAFETY: `info` is a valid record for `dladdr` to fill and `anchor` is the address of a function of this object.
    if unsafe { dladdr(anchor, &raw mut info) } == 0 || info.file.is_null() {
        return None;
    }
    // SAFETY: on success `file` points to the loader's NUL-terminated path, valid while the object stays loaded.
    let file = unsafe { std::ffi::CStr::from_ptr(info.file) }
        .to_str()
        .ok()?;
    std::path::absolute(file).ok()
}

/// Opens the library at `path` (a bare name or a full path) and names it `name`; `None` when the loader refuses it.
fn open_as(path: &str, name: &str) -> Option<Library> {
    let c = CString::new(path).ok()?;
    // SAFETY: `c` is a valid NUL-terminated string that outlives the call; the flag is a documented one.
    let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
    (!handle.is_null()).then(|| Library {
        handle,
        name: name.to_string(),
    })
}

impl Library {
    /// The first of `names` the loader can open, or `None`. The rule for a vendor library, stated identically in the door's
    /// `device/VendorLibrary.h`: first each name from the vendor wheels installed beside this library
    /// (`<site-packages>/nvidia/<package>/lib/<name>`, packages in sorted order), then each name bare through the loader's search
    /// of the system's library paths. With the vendor wheels installed they are used; without them the system toolkit's are.
    #[must_use]
    pub fn open_first(names: &[String]) -> Option<Library> {
        let wheels = own_file().map(|own| wheel_folders_beside(&own));
        wheels
            .iter()
            .flatten()
            .flat_map(|folder| names.iter().map(move |name| (folder.join(name), name)))
            .filter(|(file, _)| file.exists())
            .find_map(|(file, name)| open_as(file.to_str()?, name))
            .or_else(|| names.iter().find_map(|name| open_as(name, name)))
    }

    /// The function `name` of the library as the function-pointer type `F`, or `None` when the library has no such symbol.
    ///
    /// # Safety
    /// `F` must be an `extern "C"` function-pointer type with exactly the signature the library gives `name`.
    #[must_use]
    pub unsafe fn function<F: Copy>(&self, name: &str) -> Option<F> {
        if size_of::<F>() != size_of::<*mut c_void>() {
            return None;
        }
        let c = CString::new(name).ok()?;
        // SAFETY: `handle` came from `dlopen` and is never closed; `c` is a valid NUL-terminated string.
        let found = unsafe { dlsym(self.handle, c.as_ptr()) };
        // SAFETY: the sizes match (checked above) and the caller vouches for the signature.
        (!found.is_null()).then(|| unsafe { transmute_copy::<*mut c_void, F>(&found) })
    }

    /// The folder the library was loaded from, found through the address of its symbol `name`; `None` when it has no such symbol or
    /// the loader cannot say where it came from.
    #[must_use]
    pub fn folder(&self, name: &str) -> Option<PathBuf> {
        let c = CString::new(name).ok()?;
        // SAFETY: `handle` came from `dlopen` and is never closed; `c` is a valid NUL-terminated string.
        let address = unsafe { dlsym(self.handle, c.as_ptr()) };
        let mut info = DlInfo {
            file: std::ptr::null(),
            base: std::ptr::null_mut(),
            symbol: std::ptr::null(),
            symbol_address: std::ptr::null_mut(),
        };
        // SAFETY: `info` is a valid record for `dladdr` to fill; `address` is a symbol of the open library or null, which it refuses.
        if address.is_null()
            || unsafe { dladdr(address, &raw mut info) } == 0
            || info.file.is_null()
        {
            return None;
        }
        // SAFETY: on success `file` points to the loader's NUL-terminated path, valid while the library stays loaded.
        let file = unsafe { std::ffi::CStr::from_ptr(info.file) }
            .to_str()
            .ok()?;
        PathBuf::from(file)
            .parent()
            .map(std::path::Path::to_path_buf)
    }
}

#[cfg(test)]
mod tests {
    use super::wheel_folders_beside;
    use std::path::PathBuf;

    /// A fresh empty folder under the system's temporary folder.
    fn scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dl_rule_{label}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        dir
    }

    #[test]
    fn the_vendor_wheels_beside_a_backend_come_in_sorted_package_order() {
        let site = scratch("wheels");
        for package in ["cufft", "cuda_nvrtc", "cublas"] {
            std::fs::create_dir_all(site.join("nvidia").join(package).join("lib"))
                .expect("a package");
        }
        std::fs::create_dir_all(site.join("nvidia").join("cuda_cccl").join("include"))
            .expect("a package without lib");
        std::fs::create_dir_all(site.join("aerie_cuda")).expect("the backend folder");
        let found = wheel_folders_beside(&site.join("aerie_cuda").join("libaerie_cuda.so"));
        let names: Vec<_> = found
            .iter()
            .map(|lib| {
                lib.parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
            })
            .collect();
        assert_eq!(names, ["cublas", "cuda_nvrtc", "cufft"]);
    }

    #[test]
    fn a_backend_with_no_nvidia_folder_beside_it_looks_nowhere_but_the_loader() {
        let dist = scratch("source");
        std::fs::create_dir_all(dist.join("aerie_cuda")).expect("the backend folder");
        assert_eq!(
            wheel_folders_beside(&dist.join("aerie_cuda").join("libaerie_cuda.so")),
            Vec::<PathBuf>::new()
        );
    }
}
