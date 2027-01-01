//! The variables the shipped device table gives its tools: the list that enters the key of everything a tool makes.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use toolkit::wire;

const TABLE_TEXT: &str = include_str!("../facts/tools.json");

/// The variables this library's tools are given, in the order of the key: a variable left out of the shipped table is a variable the
/// key no longer holds.
const PASSED: [&str; 16] = [
    "PATH",
    "DEVELOPER_DIR",
    "SDKROOT",
    "MACOSX_DEPLOYMENT_TARGET",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "OBJC_INCLUDE_PATH",
    "LIBRARY_PATH",
    "COMPILER_PATH",
    "GCC_EXEC_PREFIX",
    "CCC_OVERRIDE_OPTIONS",
    "CCC_ADD_ARGS",
    "SOURCE_DATE_EPOCH",
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
];

/// Oracle: the list above, written out; the table states exactly it.
#[test]
fn the_shipped_table_states_the_variables_its_tools_are_given() {
    let table = wire::parse("the shipped table", TABLE_TEXT).unwrap();
    let stated = wire::texts(&table, "passed_variables", "the shipped table").unwrap();
    assert_eq!(stated, PASSED);
}
