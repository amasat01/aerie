//! The writer entry of each library answers exactly the `writer` member of its facts answer: one source, the wing's record.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use aerie_replay::{ask, table_of, Target};
use aether_contract::json::Contract;
use std::ffi::CStr;

/// The facts answer of the library of `target` on a machine stated whole, as its facts entry answers it.
fn facts_of(target: Target) -> String {
    let (id, compiler, stated): (&CStr, &CStr, &CStr) = match target {
        Target::Host => (
            c"host",
            c"c++ || clang version 21.0.0 || 0",
            cr#"{"headers": "roots", "gcc": false, "isa": "arm64", "l1d_bytes": 131072, "l2_bytes": 16777216, "cache_source": "stated"}"#,
        ),
        Target::Device => (
            c"cuda",
            c"nvcc || Cuda compilation tools, release 12.6, V12.6.77 || 0",
            cr#"{"device_release": "12.6", "device_arch": "sm_80"}"#,
        ),
    };
    let table = table_of(target);
    // SAFETY: the texts are NUL-terminated and `r` is the reply `ask` prepared.
    let answered = ask(table, |r| unsafe {
        (table.facts)(id.as_ptr(), compiler.as_ptr(), stated.as_ptr(), r)
    });
    assert_eq!(answered.status, 0, "{target:?} facts: {}", answered.text);
    answered.text
}

#[test]
fn the_writer_entry_answers_the_writer_member_of_the_facts_answer_in_each_library() {
    for target in [Target::Host, Target::Device] {
        let table = table_of(target);
        // SAFETY: `r` is the reply `ask` prepared.
        let written = ask(table, |r| unsafe { (table.writer)(r) });
        assert_eq!(written.status, 0, "{target:?}: {}", written.text);
        assert_eq!(written.part_lens.len(), 1, "{target:?}");
        let facts = Contract::parse(&facts_of(target)).unwrap().0;
        let member = facts
            .get("writer")
            .expect("the facts answer states its writer");
        assert_eq!(written.text, member.to_text(), "{target:?}");
    }
}
