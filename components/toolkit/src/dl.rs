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

/// The folders `patterns` name, each read relative to the folder that holds the library file `own`. A pattern is a path of segments;
/// a segment `..` goes up, a segment `*` stands for every sub-folder at that place, in sorted order (so a table of packages is not
/// kept), and any other segment is a folder name. Only existing folders are returned, in the order of the patterns.
fn folders_beside(own: &Path, patterns: &[String]) -> Vec<PathBuf> {
    let Some(home) = own.parent() else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for pattern in patterns {
        let mut level = vec![home.to_path_buf()];
        for segment in pattern.split('/') {
            level = level
                .into_iter()
                .flat_map(|folder| match segment {
                    ".." => folder.parent().map(Path::to_path_buf).into_iter().collect(),
                    "*" => sub_folders(&folder),
                    name => vec![folder.join(name)],
                })
                .collect();
        }
        found.extend(level.into_iter().filter(|folder| folder.is_dir()));
    }
    found
}

/// The folders directly inside `folder`, sorted; none when it cannot be read.
fn sub_folders(folder: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut folders: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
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
    /// The first of `names` the loader can open, or `None`. The rule for a library a package may bring along: first each name from the
    /// `folders` (patterns read beside this library, see `folders_beside`; none for a library only the system provides), in order,
    /// then each name bare through the loader's search of the system's library paths. With the package installed its library is
    /// used; without it the system's is. The door's `device/VendorLibrary.h` states the same rule.
    #[must_use]
    pub fn open_first(names: &[String], folders: &[String]) -> Option<Library> {
        let beside = own_file().map(|own| folders_beside(&own, folders));
        beside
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
    use super::folders_beside;
    use std::path::PathBuf;

    /// A fresh empty folder under the system's temporary folder.
    fn scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dl_rule_{label}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        dir
    }

    fn pattern() -> Vec<String> {
        vec!["../extras/*/lib".to_string()]
    }

    #[test]
    fn the_packages_beside_a_library_come_in_sorted_order() {
        let site = scratch("packages");
        for package in ["gamma", "alpha", "beta"] {
            std::fs::create_dir_all(site.join("extras").join(package).join("lib"))
                .expect("a package");
        }
        std::fs::create_dir_all(site.join("extras").join("delta").join("include"))
            .expect("a package without lib");
        std::fs::create_dir_all(site.join("backend")).expect("the library's folder");
        let found = folders_beside(&site.join("backend").join("libbackend.so"), &pattern());
        let names: Vec<_> = found
            .iter()
            .map(|lib| {
                lib.parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
            })
            .collect();
        assert_eq!(names, ["alpha", "beta", "gamma"]);
    }

    #[test]
    fn a_library_with_no_such_folder_beside_it_looks_nowhere_but_the_loader() {
        let dist = scratch("source");
        std::fs::create_dir_all(dist.join("backend")).expect("the library's folder");
        assert_eq!(
            folders_beside(&dist.join("backend").join("libbackend.so"), &pattern()),
            Vec::<PathBuf>::new()
        );
        assert_eq!(
            folders_beside(&dist.join("backend").join("libbackend.so"), &[]),
            Vec::<PathBuf>::new()
        );
    }
}
