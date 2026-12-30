//! A compile job that names a by-product: the toolkit reads the file the tool wrote beside its output with the named grammar into
//! the job's figures before the run's folder goes, a build served from the store answers the same figures, and the by-product
//! itself is kept nowhere.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use codec::json::J;
use common::{one_tool_table, scratch, script, unit};
use toolkit::{wire, Env, Toolkit};

/// The report the fake compiler writes beside its output: a bounded line of each compiler's spelling and one without a bound.
const REPORT: &str = "u.cpp:1:1:void big(double*)\t4096\tdynamic,bounded\nu.cpp:5:1:small\t64\tstatic\nu.cpp:9:1:grows\t16\tdynamic\n";

/// A toolkit whose compiler writes `report` as `<output stem>.su`, with the grammar `stack_usage` registered, and its store.
fn toolkit_writing(name: &str, report: &str) -> (Toolkit, std::path::PathBuf) {
    let dir = scratch(name);
    script(
        &dir.join("fakecc"),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'fakecc 1.0'; exit 0; fi\n\
             out=\"\"; prev=\"\"\nfor a in \"$@\"; do [ \"$prev\" = \"-o\" ] && out=\"$a\"; prev=\"$a\"; done\n\
             printf '{}' > \"${{out%.o}}.su\"\necho built > \"$out\"\n",
            report.replace('\t', "\\t").replace('\n', "\\n")
        ),
    );
    let env = Env::from_pairs(&[
        ("FAKE_CXX", dir.join("fakecc").to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ]);
    let tk = Toolkit::new(&one_tool_table("FAKE_CXX"), &[], env)
        .unwrap()
        .with_library("the library under test")
        .with_grammar("stack_usage", toolkit::stack_usage::grammar);
    (tk, dir.join("store"))
}

/// The unit `name` naming the by-product `.su` read with the grammar `stack_usage`.
fn unit_naming_the_report(name: &str) -> String {
    let mut request = wire::parse("unit", &unit(name, "int x;")).unwrap();
    if let J::Obj(members) = &mut request {
        let mut members = members.to_vec();
        members.push((
            "by_product".into(),
            wire::obj(vec![
                ("suffix", wire::s(".su")),
                ("grammar", wire::s("stack_usage")),
            ]),
        ));
        request = J::Obj(members.into());
    }
    wire::render(&request)
}

/// A toolkit whose compiler writes `REPORT`, and its store.
fn toolkit_writing_a_report(name: &str) -> (Toolkit, std::path::PathBuf) {
    toolkit_writing(name, REPORT)
}

/// Oracle: the lines of `REPORT` state 4096, 64 and 16 bytes, which sum to 4176; `grows` is its one line without a bound.
#[test]
fn a_job_naming_a_stack_usage_report_answers_the_sum_of_its_frames_and_the_same_on_a_hit() {
    let (tk, store) = toolkit_writing_a_report("by_product_frames");
    let request = unit_naming_the_report("u");
    let first = tk.build(&request, &store).unwrap();
    let figures = common::member(&first, "figures");
    assert_eq!(
        wire::render(&figures),
        r#"{"stack_bytes":4176,"dynamic":["grows"]}"#
    );
    let again = tk.build(&request, &store).unwrap();
    assert_eq!(common::member(&again, "hit"), J::Bool(true));
    assert_eq!(common::member(&again, "figures"), figures);
    // the by-product is read, never kept: the store holds no `.su`
    let kept: Vec<_> = walk(&store)
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e == "su"))
        .collect();
    assert!(kept.is_empty(), "{kept:?}");
}

#[test]
fn a_job_that_names_no_by_product_answers_no_frame() {
    let (tk, store) = toolkit_writing_a_report("by_product_none");
    let answer = tk.build(&unit("u", "int x;"), &store).unwrap();
    assert_eq!(wire::render(&common::member(&answer, "figures")), "{}");
}

#[test]
fn a_by_product_the_tool_did_not_write_or_an_unknown_grammar_is_refused_by_name() {
    let (tk, store) = toolkit_writing_a_report("by_product_refused");
    let absent = unit_naming_the_report("u").replace(r#""suffix":".su""#, r#""suffix":".map""#);
    let why = tk.build(&absent, &store).unwrap_err();
    assert!(
        why.message.contains("wrote no by-product u.map"),
        "{}",
        why.message
    );
    let unknown =
        unit_naming_the_report("v").replace(r#""grammar":"stack_usage""#, r#""grammar":"nope""#);
    let why = tk.build(&unknown, &store).unwrap_err();
    assert!(
        why.message.contains(r#"figures grammar "nope""#),
        "{}",
        why.message
    );
}

/// A report line whose figure does not parse is refused naming the line, and never read as a stack of 0 bytes.
#[test]
fn a_report_line_the_grammar_cannot_read_is_refused_by_name_and_never_read_as_no_stack() {
    let (tk, store) = toolkit_writing("by_product_untrusted", "u.cpp:1:1:big\t4e3\tstatic\n");
    let why = tk.build(&unit_naming_the_report("u"), &store).unwrap_err();
    assert!(
        why.message.contains(r#"u.su: figures grammar "stack_usage" cannot trust what it read: the line "u.cpp:1:1:big\t4e3\tstatic" states no frame in bytes"#),
        "{}",
        why.message
    );
}

/// A report that names no function is refused: every compile the grammar reads is of a host unit, which holds its entry at least,
/// so an empty report is a compile that did not report, not an object without a stack.
#[test]
fn an_empty_report_is_refused_by_name_and_never_read_as_no_stack() {
    let (tk, store) = toolkit_writing("by_product_empty", "");
    let why = tk.build(&unit_naming_the_report("u"), &store).unwrap_err();
    assert!(
        why.message.contains("u.su: figures grammar \"stack_usage\" cannot trust what it read: the report names no function"),
        "{}",
        why.message
    );
}

/// Every file under `dir`.
fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut found = vec![];
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(walk(&path));
        } else {
            found.push(path);
        }
    }
    found
}
