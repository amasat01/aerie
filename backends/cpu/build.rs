//! The cpu library's build facts: its identity over the inputs `inputs.txt` states, the abi number of the door's header, and the
//! table of the header trees it embeds.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a build script stops the build by panicking, and the message is what cargo prints"
)]

use std::path::PathBuf;

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    // the folder that holds the checkouts: three folders up from backends/cpu, counted on the path as cargo gave it
    let root = here
        .ancestors()
        .nth(3)
        .expect("the backend sits three folders below the checkouts");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let stated = toolkit::inputs::read_stated(&here.join("inputs.txt"), root)
        .unwrap_or_else(|why| panic!("{why}"));
    toolkit::inputs::write_build_facts(&stated, root, &out).unwrap_or_else(|why| panic!("{why}"));
    // the folders of the staged header trees, named by the environment of this build, and raptor's integer header from the
    // tree the statement names
    let staged_folder = |name: &str, variable: &str| {
        toolkit::embed::staged(name, variable).unwrap_or_else(|why| panic!("{why}"))
    };
    let raptor =
        toolkit::inputs::tree_root(&stated, root, "raptor").unwrap_or_else(|why| panic!("{why}"));
    toolkit::embed::write_table(
        &[
            (
                "aether",
                staged_folder("aether", "AERIE_CPU_AETHER_HEADERS"),
            ),
            ("eagle", staged_folder("eagle", "AERIE_CPU_EAGLE_HEADERS")),
            ("door", staged_folder("door", "AERIE_CPU_EAGLE_HEADERS")),
            ("facts", staged_folder("facts", "AERIE_CPU_FACTS_HEADERS")),
            ("ir", staged_folder("ir", "AERIE_CPU_IR_HEADERS")),
            ("raptor", raptor),
        ],
        &out.join("trees.rs"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
}
