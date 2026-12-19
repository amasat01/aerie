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
    toolkit::embed::write_documents(&here.join("facts"), &out.join("documents.rs"))
        .unwrap_or_else(|why| panic!("{why}"));
    // the facts header the units are compiled with, made from the host variant
    let generated = toolkit::facts_header::write_headers(
        &root.join("aerie/variants/host/host.json"),
        None,
        &out.join("generated"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
    // the header trees pruned to what the library's sources reach, and raptor's integer header from the tree the statement names
    let pruned = toolkit::prune::prune(&stated, root, &out.join("headers"))
        .unwrap_or_else(|why| panic!("{why}"));
    let raptor =
        toolkit::inputs::tree_root(&stated, root, "raptor").unwrap_or_else(|why| panic!("{why}"));
    toolkit::embed::write_table(
        &[
            ("aether", pruned.aether),
            ("eagle", pruned.eagle.clone()),
            ("door", pruned.eagle),
            ("facts", generated.host),
            (
                "ir",
                pruned
                    .ir
                    .expect("the inputs state the `tree ir` lines the raise links"),
            ),
            ("raptor", raptor),
        ],
        &out.join("trees.rs"),
    )
    .unwrap_or_else(|why| panic!("{why}"));
}
