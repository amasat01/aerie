//! Builds the host runtime into the cpu AERIE: the sources of eagle's C door that `sources.txt` lists in the groups core, host and
//! absent (the answers of a library without a device group) are compiled with the C++ compiler `CXX` and their objects are linked into the loadable library, which then exports
//! the door's `eg_` functions beside `aerie_v1`. The device group of the door is not built; its host-only refusals are.
//!
//! The inputs, each refused by name when absent: `AERIE_EAGLE_SRC` (the eagle source root, which holds `eagle/door/` and
//! `plugin/`), `AERIE_AETHER_SRC` (the aether source root, whose headers the door includes), `CXX` (a C++23
//! compiler) and the raptor sibling (`RAPTOR`, default the sibling folder), which holds the cpu wing's facts header and the door's
//! row header for a host-only door.
//!
//! `AERIE_SANITIZE=thread` builds the door's objects with `ThreadSanitizer` (`-fsanitize=thread`, with debug info so that a report
//! names file and line): the race gate of hawk loads the library into a `ThreadSanitizer` interpreter. The Rust code of the library
//! stays uninstrumented. Any other value is refused.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a build script stops the build by panicking, and the message is what cargo prints"
)]

use std::path::{Path, PathBuf};
use std::process::Command;

/// The reader of the door's source list is the one the device library's build uses; its device flags are not read here.
#[allow(
    dead_code,
    reason = "the file also serves the device library, whose build reads what this one does not"
)]
#[path = "../../cuda/door/object_list.rs"]
mod object_list;
use object_list::Group;

/// The value of the environment variable `name`, or a refusal naming the variable and what it must hold.
fn input(name: &str, holds: &str) -> String {
    println!("cargo:rerun-if-env-changed={name}");
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set: it names {holds}"))
}

/// The compiler flags `AERIE_SANITIZE` asks for: none when it is unset, the `ThreadSanitizer` flags for `thread`.
fn sanitizer_flags() -> Vec<String> {
    println!("cargo:rerun-if-env-changed=AERIE_SANITIZE");
    match std::env::var("AERIE_SANITIZE").as_deref() {
        Err(_) | Ok("") => Vec::new(),
        Ok("thread") => vec!["-fsanitize=thread".to_string(), "-g".to_string()],
        Ok(other) => panic!("AERIE_SANITIZE is {other}: the one sanitizer built in is `thread`"),
    }
}

/// The path `path`, or a refusal naming the missing entry and the variable that locates it.
fn existing(path: PathBuf, what: &str) -> PathBuf {
    assert!(path.exists(), "{what} is missing: {}", path.display());
    path
}

/// The sources a host-only library builds, as `sources.txt` lists them: the groups core, host and absent in list order, each with the
/// compile flags of its group.
fn host_sources(door: &Path) -> Vec<(String, Vec<String>)> {
    let text = std::fs::read_to_string(door.join("sources.txt")).expect("the door's sources.txt");
    let list = object_list::parse(&text).unwrap_or_else(|why| panic!("{why}"));
    list.sources
        .iter()
        .filter(|source| !matches!(source.group, Group::Device))
        .map(|source| {
            let flags = list.flags_of(source.group).unwrap_or_else(|| {
                panic!(
                    "sources.txt has no `flags` line for the group {:?}",
                    source.group
                )
            });
            (source.path.clone(), flags.to_vec())
        })
        .collect()
}

/// The files a compiler's dependency file (make syntax, one rule) names after the colon: the source and every header it read.
fn dependencies(depfile: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(depfile).unwrap_or_else(|why| {
        panic!(
            "the dependency file {} is unreadable: {why}",
            depfile.display()
        )
    });
    let rule = text.replace("\\\n", " ");
    let (_, files) = rule
        .split_once(": ")
        .expect("a dependency file holds one rule");
    let mut names = Vec::new();
    let mut name = String::new();
    let mut characters = files.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            // a backslash before a space belongs to the name
            '\\' if characters.peek() == Some(&' ') => name.push(characters.next().unwrap_or(' ')),
            c if c.is_whitespace() => {
                names.extend((!name.is_empty()).then(|| std::mem::take(&mut name)));
            }
            c => name.push(c),
        }
    }
    names.extend((!name.is_empty()).then_some(name));
    names
}

/// Compiles `source` of the door to an object in `out` and returns the object's path. Cargo is told to rebuild when the source
/// or any header the compiler read for it changes, wherever the include roots put that header.
fn compile(cxx: &str, flags: &[String], door: &Path, source: &str, out: &Path) -> PathBuf {
    let object = out.join(source.replace('/', "_")).with_extension("o");
    let depfile = object.with_extension("d");
    let done = Command::new(cxx)
        .args(flags)
        .args(["-MMD", "-MF"])
        .arg(&depfile)
        .args(["-c"])
        .arg(door.join(source))
        .arg("-o")
        .arg(&object)
        .output()
        .unwrap_or_else(|why| panic!("CXX {cxx} did not run: {why}"));
    assert!(
        done.status.success(),
        "{source} did not compile with {cxx}:\n{}",
        String::from_utf8_lossy(&done.stderr)
    );
    for file in dependencies(&depfile) {
        println!("cargo:rerun-if-changed={file}");
    }
    object
}

/// The runtime library the compiler `cxx` links against: the file it names for `library`.
fn compiler_runtime(cxx: &str, library: &str) -> PathBuf {
    let asked = Command::new(cxx)
        .arg(format!("-print-file-name={library}"))
        .output()
        .unwrap_or_else(|why| panic!("CXX {cxx} did not run: {why}"));
    let found = PathBuf::from(String::from_utf8_lossy(&asked.stdout).trim());
    assert!(
        found.is_absolute() && found.exists(),
        "CXX {cxx} names no {library}"
    );
    found
}

fn main() {
    let eagle = PathBuf::from(input("AERIE_EAGLE_SRC", "the eagle source root"));
    let aether = PathBuf::from(input("AERIE_AETHER_SRC", "the aether source root"));
    let cxx = input("CXX", "a C++23 compiler");
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let raptor =
        std::env::var("RAPTOR").map_or_else(|_| here.join("../../../../raptor"), PathBuf::from);
    println!("cargo:rerun-if-env-changed=RAPTOR");
    let door = existing(eagle.join("eagle/door"), "AERIE_EAGLE_SRC/eagle/door");
    let cards = raptor.join("rs/wings/cards");
    let facts = existing(
        cards.join("cpu/raptor_facts.h"),
        "the cpu wing's raptor_facts.h",
    );
    let rows = existing(
        cards.join("door/host/eagle_door_rows.h"),
        "the host door rows",
    );
    println!("cargo:rerun-if-changed={}", door.display());
    println!("cargo:rerun-if-changed={}", facts.display());
    println!("cargo:rerun-if-changed={}", rows.display());

    // what every source gets besides the flags of its group: the sanitizer, the facts header and the include roots
    let added: Vec<String> = sanitizer_flags()
        .into_iter()
        .chain([
            "-include".to_string(),
            facts.display().to_string(),
            format!("-I{}", eagle.display()),
            format!("-I{}", aether.display()),
        ])
        .collect();
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(2)
        .max(1);
    let sources = host_sources(&door);
    let (cxx, door, out) = (&cxx, &door, &out);
    let mut objects = Vec::new();
    for batch in sources.chunks(jobs) {
        std::thread::scope(|scope| {
            let running: Vec<_> = batch
                .iter()
                .map(|(source, group_flags)| {
                    // the row tables are read by Context.cpp alone
                    let rows_flags = (source == "Context.cpp")
                        .then(|| ["-include".to_string(), rows.display().to_string()])
                        .into_iter()
                        .flatten();
                    let flags: Vec<String> = group_flags
                        .iter()
                        .cloned()
                        .chain(added.iter().cloned())
                        .chain(rows_flags)
                        .collect();
                    scope.spawn(move || compile(cxx, &flags, door, source, out))
                })
                .collect();
            objects.extend(running.into_iter().map(|job| job.join().unwrap()));
        });
    }
    for object in &objects {
        println!("cargo:rustc-link-arg-cdylib={}", object.display());
    }
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos") {
        println!("cargo:rustc-link-arg-cdylib=-lc++");
        // the instrumented objects call the sanitizer's runtime, which the interpreter that loads the library carries: the link leaves
        // those calls to the load (rustc links without the compiler's default libraries, so the driver would not add the runtime)
        if !sanitizer_flags().is_empty() {
            println!("cargo:rustc-link-arg-cdylib=-Wl,-undefined,dynamic_lookup");
        }
        return;
    }
    // The objects need the C++ runtime of the compiler that made them, which may be newer than the
    // system's: the file CXX names can be a linker script that adds an archive beside it, so its
    // folder is searched too.
    let cxx_runtime = compiler_runtime(cxx, "libstdc++.so");
    let beside = cxx_runtime.parent().expect("an absolute file has a folder");
    println!("cargo:rustc-link-arg-cdylib=-L{}", beside.display());
    println!("cargo:rustc-link-arg-cdylib={}", cxx_runtime.display());
    // The compiler may call helpers of its own support archive (on aarch64, the atomics of a C++ object are such calls), and
    // the Rust link names only the shared half of that runtime: the archive of the compiler that made the objects is linked too.
    let support = compiler_runtime(cxx, "libgcc.a");
    println!("cargo:rustc-link-arg-cdylib={}", support.display());
}
