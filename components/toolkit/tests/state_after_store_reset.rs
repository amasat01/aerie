//! The counters of the door's `state` after a store reset: kept apart in their own test binary because they are per process.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use common::{fake_compiler, member, one_tool_table, scratch, unit};
use toolkit::{Env, Toolkit};

#[test]
fn stats_after_reset_are_all_zero_for_a_root_this_library_built_into() {
    let dir = scratch("state_reset");
    let fake = fake_compiler(&dir, "fakecc");
    let env = Env::from_pairs(&[
        ("FAKE_CXX", fake.to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ]);
    let tk = Toolkit::new(&one_tool_table("FAKE_CXX"), &[], env)
        .unwrap()
        .with_library("the library under test");
    let root = dir.join("s");
    tk.build(&unit("u", "int x;"), &root).unwrap();
    tk.build(&unit("u", "int x;"), &root).unwrap();
    aerie_record::store::reset(&root).unwrap();
    tk.state("reset", &root).unwrap();
    let stats = tk.state("stats", &root).unwrap();
    for key in ["hits", "misses", "tool_runs", "damaged"] {
        assert_eq!(member(&stats, key).int(), 0, "{key}");
    }
}
