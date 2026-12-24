//! The header trees a library embeds are pruned by its own build: every include its sources can write is in the tree, and every
//! aether crate its manifest depends on is a `crate` line of its inputs (the library's identity).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

use std::fs;
use std::path::Path;

/// The folder that holds the checkouts side by side.
fn checkouts() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn every_header_a_backend_can_write_into_a_unit_is_in_the_trees_its_build_prunes() {
    let root = checkouts();
    let mut rows = 0;
    for backend in ["cpu", "cuda", "embedded_c"] {
        let inputs =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../backends/{backend}/inputs.txt"));
        let stated = toolkit::inputs::Stated {
            backend: backend.to_string(),
            lines: toolkit::inputs::parse(&fs::read_to_string(&inputs).unwrap()).unwrap(),
            words: vec![],
        };
        let scratch = std::env::temp_dir().join(format!(
            "aerie_header_trees_{backend}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&scratch);
        if backend == "embedded_c" {
            // the C library embeds no tree: its build prunes none, and its inputs state none
            assert!(!stated
                .lines
                .iter()
                .any(|line| matches!(line, toolkit::inputs::Input::Tree { .. })));
            continue;
        }
        let pruned = toolkit::prune::prune(&stated, &root, &scratch).unwrap();
        let manifest = fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../backends/{backend}/Cargo.toml")),
        )
        .unwrap();
        let list = fs::read_to_string(&inputs).unwrap();
        for line in manifest.lines() {
            let Some(at) = line.find("../../../aether/") else {
                continue;
            };
            let crate_path: String = line[at + "../../../aether/".len()..]
                .chars()
                .take_while(|c| *c != '"')
                .collect();
            assert!(
                list.lines().any(|held| held == format!("crate aether/{crate_path}")),
                "{backend} depends on aether/{crate_path}, which its inputs do not state as a crate"
            );
            rows += 1;
            let src = root.join("aether").join(&crate_path).join("src");
            for file in fs::read_dir(&src)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "rs"))
            {
                let text = fs::read_to_string(file).unwrap().replace("\\\"", "\"");
                for (at, _) in text.match_indices("#include <") {
                    let name: String = text[at + 10..].chars().take_while(|c| *c != '>').collect();
                    if ["aether/", "eagle/", "plugin/"]
                        .iter()
                        .any(|p| name.starts_with(p))
                    {
                        assert!(
                            pruned.aether.join(&name).is_file()
                                || pruned.eagle.join(&name).is_file(),
                            "{backend}: a unit can include <{name}>, and the pruned trees lack it"
                        );
                        rows += 1;
                    }
                }
            }
        }
        let _ = fs::remove_dir_all(&scratch);
    }
    assert!(rows >= 6, "{rows} rows");
}
