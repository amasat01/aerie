//! The shipped tool table (`facts/tools.json`) against the toolkit's own headers: the driver and runtime-compiler functions it names, the
//! device attribute numbers and the way the driver's version is decoded are read from `cuda.h` and `nvrtc.h` of an installed toolkit, which
//! is the one independent statement of them. The other tests of this folder run the table against fakes written beside it; a table that
//! named a function the toolkit does not have would pass them all.
//!
//! The toolkit's include folder is found from `CUDA_PATH`, `CUDA_HOME`, `HAWK_NVCC` (`<root>/bin/nvcc`), else `/usr/local/cuda`. On a
//! machine with none the rows say they skipped (`[CUDA_PATH]`); a variable that names a toolkit without the headers is a failure.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test fails by panicking"
)]
mod common;
use codec::json::J;
use std::fs;
use std::path::{Path, PathBuf};
use toolkit::wire;

/// The shipped table, parsed.
fn table() -> J {
    let text =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("facts/tools.json")).unwrap();
    wire::parse("the shipped table", &text).unwrap()
}

/// The include folder of an installed toolkit, or `None` (after saying so) when no variable names one and the default place has none.
fn include_folder() -> Option<PathBuf> {
    let roots = ["CUDA_PATH", "CUDA_HOME"]
        .iter()
        .filter_map(|name| std::env::var_os(name).map(PathBuf::from))
        .chain(
            std::env::var_os("HAWK_NVCC")
                .map(PathBuf::from)
                .and_then(|nvcc| nvcc.parent()?.parent().map(Path::to_path_buf)),
        );
    let named: Vec<PathBuf> = roots.collect();
    if let Some(root) = named.first() {
        let include = root.join("include");
        assert!(
            include.join("cuda.h").is_file() && include.join("nvrtc.h").is_file(),
            "{} holds no cuda.h and nvrtc.h",
            include.display()
        );
        return Some(include);
    }
    let include = PathBuf::from("/usr/local/cuda/include");
    if include.join("cuda.h").is_file() && include.join("nvrtc.h").is_file() {
        return Some(include);
    }
    common::skipped(
        "CUDA_PATH",
        "no CUDA toolkit headers are installed on this machine",
    );
    None
}

/// Whether the header text declares a function `name`: the name, a call's opening parenthesis next, and no identifier character before.
fn declares(header: &str, name: &str) -> bool {
    header.match_indices(name).any(|(at, _)| {
        let before = header[..at].chars().next_back();
        let after = header[at + name.len()..].trim_start().chars().next();
        before.is_none_or(|c| !(c.is_alphanumeric() || c == '_')) && after == Some('(')
    })
}

/// The number an enumerator or macro is given in the header (`NAME = 75`, `#define NAME 12040`), or `None`.
fn value_of(header: &str, name: &str) -> Option<i64> {
    header.lines().find_map(|line| {
        let words: Vec<&str> = line
            .split(|c: char| c.is_whitespace() || c == '=' || c == ',')
            .filter(|w| !w.is_empty())
            .collect();
        let at = words.iter().position(|w| *w == name)?;
        words.get(at + 1)?.parse().ok()
    })
}

/// The driver functions the table names are declared by `cuda.h`, its two attribute numbers are the header's, and the version decode
/// reproduces the header's own `CUDA_VERSION`.
#[test]
fn driver_table_is_the_cuda_header() {
    let Some(include) = include_folder() else {
        return;
    };
    let header = fs::read_to_string(include.join("cuda.h")).unwrap();
    let table = table();
    let driver = table.get("device").unwrap().get("driver").unwrap();
    for (role, name) in driver.get("calls").unwrap().obj() {
        let name = name.str().unwrap();
        assert!(declares(&header, name), "{role}: cuda.h declares no {name}");
    }
    for (member, enumerator) in [
        ("major", "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR"),
        ("minor", "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR"),
    ] {
        let stated = driver.get("attributes").unwrap().get(member).unwrap().int();
        assert_eq!(
            Some(stated),
            value_of(&header, enumerator),
            "the attribute number of {member}"
        );
    }
    let decode = driver.get("version_decode").unwrap().arr();
    let (per_major, per_minor) = (decode[0].int(), decode[1].int());
    let version = value_of(&header, "CUDA_VERSION").expect("CUDA_VERSION in cuda.h");
    assert_eq!(
        (version % per_major) % per_minor,
        0,
        "CUDA_VERSION {version} is not a whole number of minors of {per_minor}"
    );
    assert!(
        version / per_major >= 11,
        "CUDA_VERSION {version} decodes to a major below 11"
    );
}

/// The runtime-compiler functions the table names are declared by `nvrtc.h`, and its success status is the header's.
#[test]
fn runtime_compile_table_is_the_nvrtc_header() {
    let Some(include) = include_folder() else {
        return;
    };
    let header = fs::read_to_string(include.join("nvrtc.h")).unwrap();
    let table = table();
    let compile = table.get("runtime_compile").unwrap();
    let calls = compile.get("calls").unwrap();
    let mut names: Vec<&str> = calls
        .obj()
        .iter()
        .filter_map(|(_, name)| name.str())
        .collect();
    for (_, image) in calls.get("images").unwrap().obj() {
        names.extend(
            ["size", "get"]
                .iter()
                .map(|k| image.get(k).unwrap().str().unwrap()),
        );
    }
    assert!(
        names.len() >= 10,
        "the table names {} runtime-compiler functions",
        names.len()
    );
    for name in names {
        assert!(declares(&header, name), "nvrtc.h declares no {name}");
    }
    assert_eq!(
        Some(compile.get("ok_status").unwrap().int()),
        value_of(&header, "NVRTC_SUCCESS"),
        "the status of success"
    );
}
