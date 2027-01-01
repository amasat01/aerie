//! Where the unit and link slots sit under a root: under `units/<2 hex>/<key>/`, never in a two-character folder of the root.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use common::{fresh_root as fresh, one_file_build as one_file};
use toolkit::store::Store;

const KEY: &str = "ab0123456789";

#[test]
fn a_slot_sits_under_units_and_never_in_a_two_character_folder_of_the_root() {
    let root = fresh("units_place");
    let entry = Store::new(&root).get_or_build(KEY, one_file).unwrap();
    assert_eq!(entry.dir, root.join("units/ab").join(KEY));
    assert!(entry.dir.join("record.json").is_file());
    assert!(!root.join("ab").exists());
}
