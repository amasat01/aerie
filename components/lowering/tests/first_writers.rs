//! Two first writers under one clean root, the build door making `units/` and the publisher making `builds/`, leave one marker
//! and both results.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use aerie_record::store::{publish, reset, Layout};
use codec::json::J;
use std::path::{Path, PathBuf};
use std::sync::Barrier;
use toolkit::store::{Built, Store};

const MARKER: &str = r#"{"format":"aerie-store","version":1}"#;

/// The inputs of a publish whose files the call writes into `work`.
fn inputs(work: &Path) -> String {
    std::fs::create_dir_all(work).unwrap();
    for name in ["linked.so", "k.c", "k.o", "k.img.src", "k.img"] {
        std::fs::write(work.join(name), name).unwrap();
    }
    let text = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/publish_inputs.json"),
    )
    .unwrap();
    text.replace("{work}", &work.display().to_string())
}

#[test]
fn two_first_writers_at_once_one_building_and_one_publishing_leave_one_marker_and_both_results() {
    let base = std::env::temp_dir().join(format!("lowering-first-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    for round in 0..50 {
        let root = base.join(format!("r{round}")).join("root");
        let work = base.join(format!("r{round}")).join("work");
        let text = inputs(&work);
        let key = "c3".repeat(32);
        let folder = Layout::new(&root).build(&key);
        let start = Barrier::new(2);
        std::thread::scope(|scope| {
            let build = scope.spawn(|| {
                start.wait();
                Store::new(&root).get_or_build("ab0123", |scratch| {
                    std::fs::write(scratch.join("o"), "x").unwrap();
                    Ok(Built {
                        files: vec!["o".into()],
                        meta: J::Null,
                    })
                })
            });
            let published = scope.spawn(|| {
                start.wait();
                publish(&text, &folder)
            });
            build.join().unwrap().unwrap();
            published.join().unwrap().unwrap();
        });
        assert_eq!(
            std::fs::read_to_string(root.join("store.json")).unwrap(),
            MARKER,
            "round {round}"
        );
        assert_eq!(
            reset(&root).unwrap(),
            r#"{"removed":["builds","units"]}"#,
            "round {round}"
        );
        let _ = std::fs::remove_dir_all(base.join(format!("r{round}")));
    }
    let _ = std::fs::remove_dir_all(&base);
}
