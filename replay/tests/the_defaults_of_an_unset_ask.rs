//! The defaults an unset ask gets, from the documents the two libraries ship.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

use aerie_lowering::facts::CardSet;

/// Oracle: the default level and the default profile the shipped documents state (`default_opt_level`, `default_profile`).
#[test]
fn the_defaults_of_an_unset_ask_are_the_ones_the_documents_state() {
    let docs = CardSet::new(&aerie_replay::merged_facts(), &[], aerie_replay::ALL_CARDS);
    assert_eq!(
        aerie_cpu_lib::host_facts::default_opt_level(&docs).unwrap(),
        "O3"
    );
    assert_eq!(
        aerie_cuda_lib::device_facts::default_opt_level(&docs).unwrap(),
        "O3"
    );
    let (gcc, clang) = (true, false);
    let default =
        |gcc, isa| aerie_cpu_lib::host_facts::default_host_profile(&docs, gcc, isa).unwrap();
    assert_eq!(default(gcc, "arm64"), "native-vector-math");
    assert_eq!(default(clang, "arm64"), "native-vector-math");
    assert_eq!(default(gcc, "x86_64"), "native-vector-math");
    assert_eq!(default(clang, "x86_64"), "native");
    assert!(aerie_cpu_lib::host_facts::default_host_profile(&docs, gcc, "riscv").is_err());
}
