//! Where the cards live: the cpu and cuda libraries make their host rows from the one file `variants/host/host.json`, and no
//! build script or staging script of this tree names another tree's cards.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test fails by panicking"
)]

use std::fs;
use std::path::Path;

/// The files of the build and staging scripts, read from this tree.
fn scripts() -> Vec<(String, String)> {
    let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = vec![];
    for backend in ["cpu", "cuda", "embedded_c"] {
        for name in ["build.rs", "door/build.rs"] {
            let path = tree.join("backends").join(backend).join(name);
            if let Ok(text) = fs::read_to_string(&path) {
                files.push((format!("backends/{backend}/{name}"), text));
            }
        }
    }
    for name in ["ci/gate.sh", "binding/build.sh", "ci/dist.sh"] {
        files.push((
            name.to_string(),
            fs::read_to_string(tree.join(name)).unwrap(),
        ));
    }
    files
}

#[test]
fn the_cpu_and_cuda_door_builds_read_the_host_rows_from_the_one_variant_file() {
    let files = scripts();
    for door in ["backends/cpu/door/build.rs", "backends/cuda/door/build.rs"] {
        let text = &files.iter().find(|(name, _)| name == door).expect(door).1;
        assert!(
            text.contains("\"aerie/variants/host/host.json\""),
            "{door} does not read the host variant"
        );
    }
    let cuda_card = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../backends/cuda/facts/cuda.json"),
    )
    .unwrap();
    assert!(
        cuda_card.contains("\"target\": \"device\""),
        "the cuda card holds rows of another target"
    );
}

#[test]
fn no_build_or_staging_script_names_the_cards_of_another_tree() {
    for (name, text) in scripts() {
        assert!(
            !text.contains("wings/cards"),
            "{name} reads cards from another tree"
        );
    }
}
