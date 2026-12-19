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
    for variable in ["HAWK_NVCC", "HAWK_DEVICE_COMPILER", "PATH"] {
        println!("cargo::rerun-if-env-changed={variable}");
    }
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
    if let Some(root) = &device_toolkit {
        let nvcc = root.join("bin/nvcc").display().to_string();
        let version =
            toolkit::inputs::tool_version(&nvcc, "--version").unwrap_or_else(|why| panic!("{why}"));
        stated.words.push(("nvcc".to_string(), version));
    }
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
    // the folders of the staged header trees, named by the environment of this build, and raptor's integer header from the
    // tree the statement names
    let staged_folder = |name: &str, variable: &str| {
        toolkit::embed::staged(name, variable).unwrap_or_else(|why| panic!("{why}"))
    };
    let raptor = toolkit::inputs::tree_root(&stated, checkouts, "raptor")
        .unwrap_or_else(|why| panic!("{why}"));
    toolkit::embed::write_table(
        &[
            (
                "aether",
                staged_folder("aether", "AERIE_CUDA_AETHER_HEADERS"),
            ),
            ("eagle", staged_folder("eagle", "AERIE_CUDA_EAGLE_HEADERS")),
            ("facts", staged_folder("facts", "AERIE_CUDA_FACTS_HEADERS")),
            ("ir", staged_folder("ir", "AERIE_CUDA_IR_HEADERS")),
            ("rtc", staged_folder("rtc", "AERIE_CUDA_RTC_HEADERS")),
            ("raptor", raptor),
        ],
        &out.join("trees.rs"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
}
