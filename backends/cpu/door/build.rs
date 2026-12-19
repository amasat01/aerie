//! Builds the runtime into the cpu library: the sources of the runtime groups the library's `inputs.txt` states (core, host and
//! absent, the answers of a library without a device group) are compiled with the C++ compiler `CXX`, each with the flags its
//! group has in the runtime's source list, and linked into the loadable library, which then exports the door's `eg_` functions
//! beside `aerie_v1`. Every path the build reads is a stated input, under the folder that holds the checkouts side by side.
//!
//! `AERIE_SANITIZE=thread` builds the runtime's objects with `ThreadSanitizer` (`-fsanitize=thread`, with debug info so that a
//! report names file and line): the race gate loads the library into a `ThreadSanitizer` interpreter. The Rust code of the
//! library stays uninstrumented. Any other value is refused.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a build script stops the build by panicking, and the message is what cargo prints"
)]

use std::path::{Path, PathBuf};
use toolkit::door_sources::{self, Compile, Group};
use toolkit::inputs::{self, Input, Stated};

/// The facts header every runtime source is compiled with, and the row tables the context source reads, from the folder that
/// holds the checkouts: both are files of the stated crate `raptor/rs/wings`.
const FACTS: &str = "raptor/rs/wings/cards/cpu/raptor_facts.h";
/// The row tables of a runtime without a device group.
const ROWS: &str = "raptor/rs/wings/cards/door/host/eagle_door_rows.h";
/// The one source that reads the row tables.
const ROWS_SOURCE: &str = "Context.cpp";

/// The compiler flags `AERIE_SANITIZE` asks for: none when it is unset, the `ThreadSanitizer` flags for `thread`.
fn sanitizer_flags() -> Vec<String> {
    println!("cargo::rerun-if-env-changed=AERIE_SANITIZE");
    match std::env::var("AERIE_SANITIZE").as_deref() {
        Err(_) | Ok("") => Vec::new(),
        Ok("thread") => vec!["-fsanitize=thread".to_string(), "-g".to_string()],
        Ok(other) => panic!("AERIE_SANITIZE is {other}: the one sanitizer built in is `thread`"),
    }
}

/// The runtime groups the statement names, in its order.
fn stated_groups(stated: &Stated) -> Vec<Group> {
    stated
        .lines
        .iter()
        .filter_map(|input| match input {
            Input::Runtime(group) => Group::named(group),
            _ => None,
        })
        .collect()
}

/// The include flag of every stated header root the runtime's sources include by their checkout's name (`aether`, `eagle`), and
/// the root of raptor's integer header (`raptor_integers.h`), which both include.
fn include_roots(stated: &Stated, root: &Path) -> Vec<String> {
    stated
        .lines
        .iter()
        .filter_map(|input| match input {
            Input::Tree { name, path }
                if ["aether", "eagle", "raptor"].contains(&name.as_str()) =>
            {
                Some(format!("-I{}", root.join(path).display()))
            }
            _ => None,
        })
        .collect()
}

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    // the folder that holds the checkouts: four folders up from backends/<id>/door, counted on the path as cargo gave it
    let root = here
        .ancestors()
        .nth(4)
        .expect("the door package sits four folders below the checkouts")
        .to_path_buf();
    let list_file = here.parent().unwrap().join("inputs.txt");
    let stated = inputs::read_stated(&list_file, &root).unwrap_or_else(|why| panic!("{why}"));
    let cxx = std::env::var("CXX").expect("CXX names the C++23 compiler the runtime is built with");
    let (facts, rows) = (root.join(FACTS), root.join(ROWS));
    for watched in [&list_file, &root.join(inputs::RUNTIME_LIST), &facts, &rows] {
        println!("cargo::rerun-if-changed={}", watched.display());
    }
    println!("cargo::rerun-if-env-changed=CXX");

    let list_path = root.join(inputs::RUNTIME_LIST);
    let list = door_sources::parse(
        &std::fs::read_to_string(&list_path).expect("the runtime's sources.txt"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
    let door = list_path.parent().unwrap();
    // what every source gets besides the flags of its group: the sanitizer, the facts header and the include roots
    let added: Vec<String> = sanitizer_flags()
        .into_iter()
        .chain(["-include".to_string(), facts.display().to_string()])
        .chain(include_roots(&stated, &root))
        .collect();
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let compiles: Vec<Compile> = door_sources::sources_of(&list, &stated_groups(&stated))
        .into_iter()
        .map(|source| {
            let group = list.flags_of(source.group).unwrap_or_else(|| {
                panic!(
                    "sources.txt has no `flags` line for the group {:?}",
                    source.group
                )
            });
            let rows_flags = (source.path == ROWS_SOURCE)
                .then(|| ["-include".to_string(), rows.display().to_string()])
                .into_iter()
                .flatten();
            Compile {
                program: cxx.clone(),
                args: group
                    .iter()
                    .cloned()
                    .chain(added.iter().cloned())
                    .chain(rows_flags)
                    .collect(),
                source: door.join(&source.path),
                object: door_sources::object_of(&out, source),
            }
        })
        .collect();
    let parallel = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(2);
    door_sources::compile_all(&compiles, parallel).unwrap_or_else(|why| panic!("{why}"));
    for compile in &compiles {
        println!("cargo::rustc-link-arg-cdylib={}", compile.object.display());
    }
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos") {
        println!("cargo::rustc-link-arg-cdylib=-lc++");
        // the instrumented objects call the sanitizer's runtime, which the interpreter that loads the library carries: the link
        // leaves those calls to the load (rustc links without the compiler's default libraries, so the driver would not add it)
        if !sanitizer_flags().is_empty() {
            println!("cargo::rustc-link-arg-cdylib=-Wl,-undefined,dynamic_lookup");
        }
        return;
    }
    // The objects need the C++ runtime of the compiler that made them, which may be newer than the system's: the file CXX names
    // can be a linker script that adds an archive beside it, so its folder is searched too.
    let cxx_runtime =
        toolkit::link::compiler_runtime(&cxx, "libstdc++.so").unwrap_or_else(|why| panic!("{why}"));
    let beside = cxx_runtime.parent().expect("an absolute file has a folder");
    println!("cargo::rustc-link-arg-cdylib=-L{}", beside.display());
    println!("cargo::rustc-link-arg-cdylib={}", cxx_runtime.display());
    // The compiler may call helpers of its own support archive (on aarch64, the atomics of a C++ object are such calls), and the
    // Rust link names only the shared half of that runtime: the archive of the compiler that made the objects is linked too.
    let support =
        toolkit::link::compiler_runtime(&cxx, "libgcc.a").unwrap_or_else(|why| panic!("{why}"));
    println!("cargo::rustc-link-arg-cdylib={}", support.display());
}
