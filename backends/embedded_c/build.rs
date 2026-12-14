//! The library's identity, abi number and target id, fixed at build time: a C unit includes nothing of ours, so no header tree is
//! embedded. The target id is the canonical spelling of the `request` of the manifest source, so the word the library checks a
//! caller's target against is the one its manifest states.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a build script stops the build by panicking, and the message is what cargo prints"
)]

include!("../../components/lowering/build_support.rs");

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    write_build_facts(&here);
    let manifest_path = here.join("aerie.json");
    println!("cargo:rerun-if-changed={}", manifest_path.display());
    let manifest = std::fs::read_to_string(manifest_path).unwrap();
    let request = manifest
        .split("\"request\": \"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("aerie.json states a request");
    let id = aerie_manifest::target::canonical(request).unwrap();
    std::fs::write(
        PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("target.txt"),
        id,
    )
    .unwrap();
}
