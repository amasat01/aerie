//! The embedded-c library's build facts: its identity over the inputs `inputs.txt` states, the abi number of the door's header,
//! and its target id. A C unit includes nothing of ours, so no header tree is embedded. The target id is the canonical spelling
//! of the `request` of the manifest source, as the manifest reader states it, so the word the library checks a caller's
//! target against is the one its manifest states.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a build script stops the build by panicking, and the message is what cargo prints"
)]

use std::path::PathBuf;

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    // the folder that holds the checkouts: three folders up from backends/embedded_c, counted on the path as cargo gave it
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
    let manifest = aerie_manifest::manifest::read(&here).unwrap_or_else(|why| panic!("{why}"));
    let rows = manifest
        .get("targets")
        .map(codec::json::J::arr)
        .unwrap_or_default();
    let [row] = rows else {
        panic!(
            "the embedded-c manifest states one target; it states {}",
            rows.len()
        )
    };
    let id = row
        .get("request")
        .and_then(codec::json::J::str)
        .expect("a checked manifest row states its request");
    std::fs::write(out.join("target.txt"), id).unwrap();
}
