//! The cuda library's build facts: its identity over the inputs `inputs.txt` states (and, with the device runtime, the version of
//! the toolkit's `nvcc`), the abi number of the door's header, the header trees it embeds, and the one decision of how it is
//! built: with or without the device runtime.
//!
//! The rule. The library embeds eagle's device runtime (the device group of its C door) exactly when the machine that builds it has
//! a CUDA toolkit: the `compiler` tool of `facts/tools.json`, found the way the library finds it at run time (`HAWK_NVCC`, else
//! `nvcc` on `PATH`; `HAWK_DEVICE_COMPILER=nvrtc` selects the runtime compile library, which cannot build the objects, so it
//! builds without). The toolkit root is the folder above the folder of that tool, as the table's `process_env.root_of` states it.
//! Without a toolkit (a Mac, a machine with no CUDA) the library is built without the door: it exports `aerie_v1` alone and its
//! machine answer states `runs_here` false with a `why` that says it was built without the device runtime. A library built
//! without a toolkit can therefore never answer that it runs. The decision is made here once: this script sets the cfg
//! `device_runtime` for the library's own code and hands the root to the door package, whose build script compiles and links the
//! objects.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a build script stops the build by panicking, and the message is what cargo prints"
)]

use std::path::{Path, PathBuf};
use toolkit::{discover, wire, Env};

/// The root of the CUDA toolkit this build can compile with, or `None` when the machine has none.
fn toolkit_root(here: &Path) -> Option<PathBuf> {
    let table = std::fs::read_to_string(here.join("facts/tools.json")).expect("facts/tools.json");
    let spec = wire::parse("the tool table", &table).unwrap_or_else(|why| panic!("{why}"));
    let env = Env::process();
    let machine = discover::find(&spec, &env, &discover::Answers::default(), &[])
        .unwrap_or_else(|why| panic!("{why}"));
    machine.tool("compiler")?;
    let vars = discover::child_env(&spec, &env, &machine).unwrap_or_else(|why| panic!("{why}"));
    vars.get("CUDA_PATH").map(PathBuf::from)
}

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    // the folder that holds the checkouts: three folders up from backends/cuda, counted on the path as cargo gave it
    let checkouts = here
        .ancestors()
        .nth(3)
        .expect("the backend sits three folders below the checkouts");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let mut stated = toolkit::inputs::read_stated(&here.join("inputs.txt"), checkouts)
        .unwrap_or_else(|why| panic!("{why}"));
    let device_toolkit = toolkit_root(&here);
    // the list's `env ... finds compiler` line: those names find the tool, and its version (`none` without a toolkit) is a word
    let version = device_toolkit.as_ref().map(|root| {
        let nvcc = root.join("bin/nvcc").display().to_string();
        toolkit::inputs::tool_version(&nvcc, "--version").unwrap_or_else(|why| panic!("{why}"))
    });
    stated
        .finds_tool("compiler", version)
        .unwrap_or_else(|why| panic!("{why}"));
    toolkit::inputs::write_build_facts(&stated, checkouts, &out)
        .unwrap_or_else(|why| panic!("{why}"));
    println!("cargo::rustc-check-cfg=cfg(device_runtime)");
    if let Some(root) = device_toolkit {
        println!("cargo::rustc-cfg=device_runtime");
        println!("cargo::metadata=root={}", root.display());
        // the binding's build reads the root from this build's own report, so it never discovers a toolkit a second time
        println!(
            "cargo::rustc-env=AERIE_CUDA_TOOLKIT_ROOT={}",
            root.display()
        );
    }
    toolkit::embed::write_documents(&here.join("facts"), &out.join("documents.rs"))
        .unwrap_or_else(|why| panic!("{why}"));
    // the facts header the device units are compiled with, made from the library's own card
    let generated = toolkit::facts_header::write_headers(
        &checkouts.join("aerie/variants/host/host.json"),
        Some(&here.join("facts/cuda.json")),
        &out.join("generated"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
    // the header trees pruned to what the library's sources reach, and raptor's integer header from the tree the statement names
    let pruned = toolkit::prune::prune(&stated, checkouts, &out.join("headers"))
        .unwrap_or_else(|why| panic!("{why}"));
    // The runtime compiler has no system C++ headers: the library serves it aether's shims of them under their bare standard
    // names and eagle's layout header under the name the unit includes. The offline compiler never sees this tree (it would shadow
    // the host's own standard headers), so it is no include root of any other tree. The integer header of raptor includes
    // <stdint.h> too: the same shim serves that name.
    let shims = [
        "cstddef",
        "cstdint",
        "type_traits",
        "utility",
        "concepts",
        "cmath",
        "atomic",
    ]
    .map(|name| (format!("aether/rtc/{name}"), name.to_string()));
    let mut files: Vec<(&str, &str)> = shims
        .iter()
        .map(|(from, to)| (from.as_str(), to.as_str()))
        .collect();
    files.push(("aether/rtc/cstdint", "stdint.h"));
    files.push(("eagle/plugin/gref_layout.h", "plugin/gref_abi.h"));
    let rtc = toolkit::prune::stage_files(checkouts, &files, &out.join("headers/rtc"))
        .unwrap_or_else(|why| panic!("{why}"));
    let raptor = toolkit::inputs::tree_root(&stated, checkouts, "raptor")
        .unwrap_or_else(|why| panic!("{why}"));
    toolkit::embed::write_table(
        &[
            ("aether", pruned.aether),
            ("eagle", pruned.eagle),
            (
                "facts",
                generated
                    .device
                    .expect("the build writes the device header"),
            ),
            ("rtc", rtc),
            ("raptor", raptor),
        ],
        &out.join("trees.rs"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
}
