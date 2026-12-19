//! The entry table of each library: abi, name, identity, the render call that reaches the writer crate, the facts entry and its
//! refusals, the refusal of the target the other library serves, and the reply protocol: a reply of another size is not written.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

use aerie_lowering::aerie_h::{ObReply, ObTable};
use aerie_lowering::lower::request::Target;
use aerie_replay::{ask, Answered};
use std::ffi::CStr;

/// Both libraries: the target each serves, its name, and a stated machine and compiler its facts question takes.
const LIBRARIES: [(Target, &str, &CStr, &CStr, &CStr); 2] = [
    (
        Target::Host,
        "cpu",
        c"host",
        c"c++ || Apple clang version 21.0.0 || 0",
        c"{\"headers\":\"roots\",\"gcc\":false}",
    ),
    (
        Target::Device,
        "cuda",
        c"cuda",
        c"/usr/local/cuda/bin/nvcc || Cuda compilation tools, release 12.6, V12.6.77 || 0",
        c"{\"device_release\":\"12.6\"}",
    ),
];

/// The table of the library that serves `target`.
fn table(target: Target) -> &'static ObTable {
    aerie_replay::table_of(target)
}

#[test]
fn each_table_forwards_and_identifies() {
    for (target, name, ..) in LIBRARIES {
        table_forwards_and_identifies(table(target), name);
    }
}

/// The checks of one library's table.
fn table_forwards_and_identifies(t: &ObTable, name: &str) {
    // SAFETY: name and identity are static NUL-terminated texts of the library.
    let (named, identity) = unsafe { (CStr::from_ptr(t.name), CStr::from_ptr(t.identity)) };
    assert_eq!(
        (t.abi, named.to_str().unwrap()),
        (header_number("OB_ABI"), name)
    );
    assert_eq!(identity.to_bytes().len(), 64);
    let refused = render(t, "{}", 0);
    assert_eq!(
        (refused.status, refused.text.as_str(), refused.code.as_str()),
        (
            2,
            "not in this build: an old-shape contract (a typed contract carries \"v\")",
            ""
        )
    );
}

/// The number the header defines under `name`.
fn header_number(name: &str) -> u32 {
    let header = include_str!("../../contract/aerie.h");
    let prefix = format!("#define {name} ");
    let line = header.lines().find_map(|l| l.strip_prefix(prefix.as_str()));
    line.unwrap().trim().parse().unwrap()
}

/// The facts answer of `t` for a target, a compiler and a stated machine (NULL: none).
fn facts(t: &ObTable, target: &CStr, compiler: &CStr, stated: Option<&CStr>) -> Answered {
    let stated = stated.map_or(std::ptr::null(), CStr::as_ptr);
    // SAFETY: the texts are NUL-terminated and the reply is the one `ask` prepares.
    ask(t, |reply| unsafe {
        (t.facts)(target.as_ptr(), compiler.as_ptr(), stated, reply)
    })
}

#[test]
fn each_facts_entry_refuses_what_is_not_its_own() {
    for (target, _, name, compiler, _) in LIBRARIES {
        facts_entry_refuses(table(target), (name, compiler));
    }
}

#[test]
fn a_facts_question_for_the_other_librarys_target_is_refused_by_name() {
    for (target, name, _, compiler, stated) in LIBRARIES {
        let (other, other_name, ..) = LIBRARIES.iter().find(|row| row.0 != target).unwrap();
        let asked = LIBRARIES.iter().find(|row| row.0 == *other).unwrap().2;
        let refused = facts(table(target), asked, compiler, Some(stated));
        assert_eq!(refused.status, 2, "{name} asked for {other_name}'s target");
        assert!(
            refused.text.contains(name) && refused.text.contains(asked.to_str().unwrap()),
            "{}",
            refused.text
        );
    }
}

/// The checks of one library's facts entry: a target nobody serves and a malformed stated machine are the caller's mistakes
/// (status 2). The answer of its own target reads the data documents beside the library file, so it is checked on the built
/// libraries (ci/conformance.c), not on the crates linked into this test.
fn facts_entry_refuses(t: &ObTable, (target, compiler): (&CStr, &CStr)) {
    let refused = facts(t, c"fast", compiler, None);
    assert_eq!(refused.status, 2);
    assert!(refused.text.contains("fast"), "{}", refused.text);
    assert_eq!(facts(t, target, compiler, Some(c"{\"nope\":1}")).status, 2);
}

#[test]
fn a_reply_of_another_size_is_not_written_and_answers_a_bad_argument() {
    for (target, _, name, compiler, _) in LIBRARIES {
        let t = table(target);
        let mut reply = ObReply {
            struct_size: u32::try_from(std::mem::size_of::<ObReply>()).unwrap() - 8,
            n_parts: 0,
            code: std::ptr::null(),
            text: std::ptr::null(),
            len: 0,
            part_lens: [0; 4],
            keep: std::ptr::null_mut(),
        };
        // SAFETY: the texts are NUL-terminated; the reply is a live struct of the size the member reads.
        let status = unsafe {
            (t.facts)(
                name.as_ptr(),
                compiler.as_ptr(),
                std::ptr::null(),
                &raw mut reply,
            )
        };
        assert_eq!(status, 2);
        assert!(
            reply.text.is_null() && reply.keep.is_null() && reply.len == 0 && reply.n_parts == 0
        );
    }
}

/// The answer of rendering `contract` with the walk `walk` in a fresh context of the library.
fn render(t: &ObTable, contract: &str, walk: u32) -> Answered {
    // SAFETY: the context is made and freed here; the contract is valid for its length.
    unsafe {
        let c = (t.ctx_new)();
        let answered = ask(t, |reply| {
            (t.render)(c, walk, contract.as_ptr().cast(), contract.len(), reply)
        });
        (t.ctx_free)(c);
        answered
    }
}

/// A well-formed typed unit of the host target that holds no walk. Its `"v"` is the typed contract's own member, which the
/// writers read; it is not the request's version member, which no longer exists.
const UNIT: &str = r#"{"v":2,"name":"axpb","scalar":"Float64","kind":{"guard":"Default","lanes":false,"sink":"Plain"},"form":"Plain","sinks":[5],"walk":{"access":"SampleLocal","slots":[{"role":"Mutable","name":"y","dtype":"F64","shape":[],"index":0,"zeroed":false},{"role":"PlaneIn","name":"x","dtype":"F64","shape":[],"index":1,"zeroed":false},{"role":"Uniform","name":"a","dtype":"F64","shape":[],"index":2,"zeroed":false},{"role":"Uniform","name":"b","dtype":"F64","shape":[],"index":3,"zeroed":false}]},"rows":1,"build":{"form":{"lazy_leaf_width":32,"rolled_fold_min":16,"lean_width":4,"uniform_run":32},"fold_form":"Auto","lanes":{"run_max":32,"block_run":1024,"tile":[64,1024]},"linalg_max_dim":32,"cells_row":32,"blend":true,"warps":1},"machine":{"isa":"Arm64","exact_libm":true,"routed_pow":false,"caches":{"l1d_bytes":131072,"l2_bytes":16777216,"source":"sysctl hw.perflevel0.l1dcachesize/l2cachesize"},"select_weight":{}},"exports":"Derived","literal_table":false,"planed_scratch":[]}"#;

/// The status and reason of rendering `contract` with the walk `walk` in a fresh context of the host library.
fn render_refusal(contract: &str, walk: u32) -> (i32, String) {
    let refused = render(table(Target::Host), contract, walk);
    (refused.status, refused.text)
}

#[test]
fn a_refusal_status_follows_its_kind() {
    // a request the library cannot read is a bad argument (status 2)
    let (status, reason) = render_refusal(r#"{"v":2,"name":"k","scalar":"Bogus"}"#, 0);
    assert_eq!(
        (status, reason.as_str()),
        (2, "not in this build: member Bogus of scalar")
    );
    // a unit of another contract version is refused naming both versions, where the texts once carried a version tag
    let (status, reason) = render_refusal(&UNIT.replacen("\"v\":2", "\"v\":1", 1), 0);
    assert_eq!(
        (status, reason.as_str()),
        (
            2,
            "not in this build: contract version 1, this build reads version 2"
        )
    );
    // a well-formed request for a construct the build does not write is the refused status (1)
    let (status, reason) = render_refusal(UNIT, u32::MAX);
    assert_eq!(status, 1);
    assert_eq!(
        reason,
        "not in this build: a unit with no walk (team stage)"
    );
}
