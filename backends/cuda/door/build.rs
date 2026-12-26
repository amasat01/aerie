//! Builds the device runtime into the cuda library, when the library was built with it (the rule is in `../build.rs`): the
//! sources of the runtime groups the library's `inputs.txt` states (core, host and device) are compiled and linked into the
//! loadable library, which then exports the door's `eg_` functions beside `aerie_v1`. Without a toolkit this script builds
//! nothing and the library exports `aerie_v1` alone. Every path the build reads is a stated input, under the folder that holds
//! the checkouts side by side; the toolkit root comes from the library's build script (`DEP_AERIE_CUDA_DEVICE_ROOT`).
//!
//! The list's own `flags <group>` lines are the law of the flags of the C++ sources (the device group is the one built without
//! `EAGLE_CPU_ONLY` and sees the toolkit's headers); the `.cu` source goes to `nvcc` with device code for every served
//! architecture; the CUDA runtime is linked statically so the library asks the process for the driver alone; the vendor
//! libraries are loaded by the runtime at use.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a build script stops the build by panicking, and the message is what cargo prints"
)]

use std::path::{Path, PathBuf};
use toolkit::door_sources::{self, Compile, Group, List};
use toolkit::facts_header::{write_headers, Headers};

mod gencode;
use gencode::gencode;
use toolkit::inputs::{self, Input, Stated};

/// The GPU architectures the device code is built for: device code for each and the intermediate code of the newest, so a later
/// GPU can still load it. The facts cards state hardware rows by nearest capability, not a served list, so the list is stated
/// here: the runtime owner's default.
const SERVED_ARCHS: [u32; 4] = [61, 70, 80, 90];
/// The one source that reads the row tables.
const ROWS_SOURCE: &str = "Context.cpp";
/// The host variant, from the folder that holds the checkouts: the host numbers the cpu library shares. The host facts header
/// every C++ source is compiled with, the device facts header the `.cu` source is compiled with and the row tables of a runtime
/// with a device group are made from it and from the library's own card into this build's output folder.
const HOST_CARD: &str = "aerie/variants/host/host.json";
/// The library's own card, in its own folder (the door package sits one folder below it).
const DEVICE_CARD: &str = "facts/cuda.json";

/// What the build reads, each path checked to exist when this is made.
struct Build {
    /// The CUDA toolkit root.
    toolkit: PathBuf,
    /// The C++ compiler, also the host compiler of `nvcc`.
    cxx: String,
    /// The folder that holds the checkouts.
    root: PathBuf,
    /// The library's stated inputs.
    stated: Stated,
    /// The generated headers of this build.
    headers: Headers,
}

/// The path `path`, or a refusal naming the missing entry.
fn existing(path: PathBuf, what: &str) -> PathBuf {
    assert!(path.exists(), "{what} is missing: {}", path.display());
    path
}

/// The flags `-include <file>`.
fn force_include(file: &Path) -> [String; 2] {
    ["-include".to_string(), file.display().to_string()]
}

impl Build {
    /// The include flag of every stated header root the runtime's sources include by their checkout's name, and the root of
    /// raptor's integer header (`raptor_integers.h`), which both include.
    fn roots(&self) -> Vec<String> {
        inputs::include_roots(&self.stated, &self.root)
            .iter()
            .map(|folder| format!("-I{}", folder.display()))
            .collect()
    }

    /// The runtime groups the statement names.
    fn groups(&self) -> Vec<Group> {
        self.stated
            .lines
            .iter()
            .filter_map(|input| match input {
                Input::Runtime(group) => Group::named(group),
                _ => None,
            })
            .collect()
    }

    /// The compiles of the stated groups' sources, each with the flags of its kind: the `.cu` source goes to `nvcc`, the device
    /// group sees the CUDA headers, the one source that reads the row tables gets them, and every other source is host code
    /// with the flags of its group.
    fn compiles(&self, list: &List, door: &Path, out: &Path) -> Vec<Compile> {
        let host_facts = self.headers.host.join("raptor_facts.h");
        let flags_of = |group: Group| -> Vec<String> {
            list.flags_of(group)
                .unwrap_or_else(|| {
                    panic!("sources.txt has no `flags` line for the group {group:?}")
                })
                .iter()
                .cloned()
                .chain(force_include(&host_facts))
                .chain(self.roots())
                .collect()
        };
        let rows = self.headers.rows.clone();
        let device_code: Vec<String> = ["-std=c++20", "-O2"]
            .map(ToString::to_string)
            .into_iter()
            .chain(gencode(&SERVED_ARCHS))
            .chain(
                [
                    "-Wno-deprecated-gpu-targets",
                    "-Werror",
                    "all-warnings",
                    "-ccbin",
                    &self.cxx,
                    "-Xcompiler",
                    "-fPIC,-fvisibility=hidden,-Wall,-Wextra",
                    "-DAETHER_HAS_CUDA",
                    "-diag-suppress=20050",
                    // nvcc names its intermediate host file after the object (beside it), not after a process id in
                    // the temporary folder; that name becomes the object's file symbol and its static initialiser's
                    // name, so two builds of one source give the same bytes
                    "-objtemp",
                ]
                .map(ToString::to_string),
            )
            .chain(force_include(
                &self
                    .headers
                    .device
                    .as_ref()
                    .expect("the build writes the device header")
                    .join("raptor_facts.h"),
            ))
            .chain(self.roots())
            .collect();
        let nvcc = existing(self.toolkit.join("bin/nvcc"), "the toolkit's nvcc");
        door_sources::sources_of(list, &self.groups())
            .into_iter()
            .map(|source| {
                let is_cuda = Path::new(&source.path)
                    .extension()
                    .is_some_and(|ext| ext == "cu");
                let (program, args) = if is_cuda {
                    (nvcc.display().to_string(), device_code.clone())
                } else {
                    let mut args = flags_of(source.group);
                    if source.group == Group::Device {
                        args.extend([
                            "-isystem".to_string(),
                            self.toolkit.join("include").display().to_string(),
                        ]);
                    }
                    if source.path == ROWS_SOURCE {
                        args.extend(force_include(&rows));
                    }
                    (self.cxx.clone(), args)
                };
                Compile {
                    program,
                    args,
                    source: door.join(&source.path),
                    object: door_sources::object_of(out, source),
                }
            })
            .collect()
    }

    /// Hands the linker the objects, the static CUDA runtime and the C++ runtime of the compiler that made the objects.
    fn link(&self, compiles: &[Compile]) {
        let cudart = existing(
            self.toolkit.join("lib64/libcudart_static.a"),
            "the toolkit's static CUDA runtime",
        );
        for compile in compiles {
            println!("cargo::rustc-link-arg-cdylib={}", compile.object.display());
        }
        // The CUDA runtime is linked statically (the linker script of the build keeps its symbols out of the exports), so the
        // library needs the driver alone at run time.
        for flag in [
            format!("-L{}", cudart.parent().unwrap().display()),
            "-lcudart_static".to_string(),
            "-ldl".to_string(),
            "-lrt".to_string(),
            "-pthread".to_string(),
        ] {
            println!("cargo::rustc-link-arg-cdylib={flag}");
        }
        // The objects need the C++ runtime of the compiler that made them, which may be newer than the system's: the file CXX
        // names can be a linker script that adds an archive beside it, so its folder is searched too.
        let cxx_runtime = toolkit::link::compiler_runtime(&self.cxx, "libstdc++.so")
            .unwrap_or_else(|why| panic!("{why}"));
        let beside = cxx_runtime.parent().expect("an absolute file has a folder");
        println!("cargo::rustc-link-arg-cdylib=-L{}", beside.display());
        println!("cargo::rustc-link-arg-cdylib={}", cxx_runtime.display());
        // The compiler may call helpers of its own support archive (on aarch64, the atomics of a C++ object are such calls), and
        // the Rust link names only the shared half of that runtime: the archive of the compiler that made the objects is linked.
        let support = toolkit::link::compiler_runtime(&self.cxx, "libgcc.a")
            .unwrap_or_else(|why| panic!("{why}"));
        println!("cargo::rustc-link-arg-cdylib={}", support.display());
        // These archives follow the C library on the Rust link line, and an archive is searched once, where it stands: a call of
        // theirs into the part of the C library that is linked statically into every object (`atexit` on aarch64) would stay
        // unresolved until the library is opened. The C library is named again after them.
        println!("cargo::rustc-link-arg-cdylib=-lc");
    }
}

fn main() {
    // stated on every run, also the one that finds no toolkit and builds nothing: without a line of its own a
    // script is run again on any change in its package, and nothing says what it read
    println!("cargo::rerun-if-changed=build.rs");
    let Ok(toolkit_root) = std::env::var("DEP_AERIE_CUDA_DEVICE_ROOT") else {
        return;
    };
    assert!(
        std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "linux"),
        "the device runtime is built for Linux only"
    );
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    // the folder that holds the checkouts: four folders up from backends/<id>/door, counted on the path as cargo gave it
    let root = here
        .ancestors()
        .nth(4)
        .expect("the door package sits four folders below the checkouts")
        .to_path_buf();
    let list_file = here.parent().unwrap().join("inputs.txt");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let headers = write_headers(
        &root.join(HOST_CARD),
        Some(&here.parent().unwrap().join(DEVICE_CARD)),
        &out.join("generated"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
    let build = Build {
        headers,
        stated: inputs::read_stated(&list_file, &root).unwrap_or_else(|why| panic!("{why}")),
        cxx: std::env::var("CXX")
            .expect("CXX names the C++23 compiler, also the host compiler of nvcc"),
        toolkit: PathBuf::from(toolkit_root),
        root,
    };
    let list_path = build.root.join(inputs::RUNTIME_LIST);
    for watched in [&list_file, &list_path] {
        println!("cargo::rerun-if-changed={}", watched.display());
    }
    println!("cargo::rerun-if-env-changed=CXX");
    let list = door_sources::parse(
        &std::fs::read_to_string(&list_path).expect("the runtime's sources.txt"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
    let compiles = build.compiles(&list, list_path.parent().unwrap(), &out);
    let parallel = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(2);
    door_sources::compile_all(&compiles, parallel).unwrap_or_else(|why| panic!("{why}"));
    build.link(&compiles);
}
