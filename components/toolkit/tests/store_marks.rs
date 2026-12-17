//! Where the unit and link slots sit under a root and how a build marks the root: the slots are under `units/<2 hex>/<key>/`,
//! the first writer that finds the root clean marks it, and a reset removes the layout of a root this library built into.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use aerie_record::store::reset;
use common::{fresh_root as fresh, one_file_build as one_file};
use std::fs;
use std::path::Path;
use toolkit::store::Store;
use toolkit::{HeaderTree, Refusal};

const KEY: &str = "ab0123456789";
const MARKER: &str = r#"{"format":"aerie-store","version":1}"#;

/// The names under `root`, sorted.
fn names(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(root)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn a_build_under_a_clean_root_marks_it_and_reset_then_leaves_no_folder_of_the_layout() {
    let root = fresh("clean");
    Store::new(&root).get_or_build(KEY, one_file).unwrap();
    assert_eq!(fs::read_to_string(root.join("store.json")).unwrap(), MARKER);
    assert_eq!(reset(&root).unwrap(), r#"{"removed":["units"]}"#);
    assert_eq!(names(&root), ["store.json"]);
}

#[test]
fn a_build_under_a_root_that_holds_a_foreign_store_json_writes_its_slots_and_never_replaces_that_file_and_reset_refuses(
) {
    let root = fresh("foreign");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("store.json"), "mine").unwrap();
    let entry = Store::new(&root).get_or_build(KEY, one_file).unwrap();
    assert!(entry.dir.join("record.json").is_file());
    assert_eq!(fs::read_to_string(root.join("store.json")).unwrap(), "mine");
    let why = reset(&root).unwrap_err();
    assert!(why.message.contains("did not write"), "{}", why.message);
    assert!(entry.dir.join("record.json").is_file());
}

#[test]
fn a_build_under_a_root_holding_only_an_older_versions_two_character_folders_marks_it_and_reset_leaves_those_folders(
) {
    let root = fresh("older");
    fs::create_dir_all(root.join("cd/cd0123")).unwrap();
    fs::write(root.join("cd/cd0123/record.json"), "old").unwrap();
    Store::new(&root).get_or_build(KEY, one_file).unwrap();
    assert!(root.join("store.json").is_file());
    assert_eq!(reset(&root).unwrap(), r#"{"removed":["units"]}"#);
    assert_eq!(names(&root), ["cd", "store.json"]);
    assert!(root.join("cd/cd0123/record.json").is_file());
}

#[test]
fn a_build_that_fails_before_writing_anything_leaves_a_clean_root_unmarked() {
    let root = fresh("failed");
    let refused = Store::new(&root).get_or_build("../x", one_file);
    assert!(refused.is_err());
    assert!(
        !root.exists(),
        "a root was made for a build that wrote nothing"
    );
}

#[test]
fn the_first_job_slot_under_a_clean_root_marks_it_and_reset_removes_the_jobs_folder() {
    let root = fresh("jobs");
    let _permit = toolkit::jobs::acquire(&root, 1).unwrap();
    assert_eq!(fs::read_to_string(root.join("store.json")).unwrap(), MARKER);
    assert_eq!(reset(&root).unwrap(), r#"{"removed":["jobs"]}"#);
}

#[test]
fn serving_a_header_tree_under_a_clean_root_marks_it_and_reset_removes_the_headers_folder() {
    const TREE: HeaderTree = HeaderTree {
        name: "inc",
        files: &[("a.h", b"int a;")],
    };
    let root = fresh("headers");
    let served = TREE.serve(&root).unwrap();
    assert!(served.join("a.h").is_file());
    assert_eq!(fs::read_to_string(root.join("store.json")).unwrap(), MARKER);
    assert_eq!(reset(&root).unwrap(), r#"{"removed":["headers"]}"#);
}

#[test]
fn a_failed_first_build_leaves_a_marked_root_and_no_empty_slot_folder() {
    let root = fresh("failed_build");
    let refused = Store::new(&root).get_or_build(KEY, |_| Err(Refusal::bad("the tool failed")));
    assert!(refused.is_err());
    assert_eq!(fs::read_to_string(root.join("store.json")).unwrap(), MARKER);
    assert!(
        !root.join("units").join(&KEY[..2]).join(KEY).exists(),
        "the failed build left its slot folder"
    );
}
