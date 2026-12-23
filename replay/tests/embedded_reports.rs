//! The report of every C unit the embedded-c library builds is pinned: each call of the fixture is lowered by that library, each unit
//! it writes is built (audited, and checked by the machine's C compiler under both dialects), and the finished report file of the
//! build is compared with its pin, a SHA-256 in `tests/data/embedded_report_digests.txt`. A call the library refuses is pinned by its
//! reason. A change to a report, to a rule it states or to the text it was made from fails here and is a decision, never a side
//! effect. A machine with no C compiler checks nothing and says so in a `skipped:` line.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod common;
mod pins;
mod typed;
use aerie_embedded_c_lib::CBackend;
use aerie_lowering::tool;
use aether_contract::json::Contract;
use codec::json::{self, J};

/// The file of the report pins, in `tests/data`.
const PINS: &str = "embedded_report_digests.txt";

/// The library's machine answer for this machine, as text; none when it has no C compiler.
fn machine_of(root: &std::path::Path) -> Option<String> {
    let ask = format!(
        r#"{{"target": "embedded-c", "options": {{}}, "opt_level": "O1", "root": "{}"}}"#,
        root.display()
    );
    let answer = tool::machine(&CBackend, &ask).unwrap();
    match json::parse(&answer).unwrap().get("tools_absent") {
        Some(J::Str(_)) => None,
        _ => Some(answer),
    }
}

/// The finished report of the build of the unit `name` whose text is `text`.
fn report_of(machine: &str, name: &str, text: &str, root: &std::path::Path) -> String {
    let request = format!(r#"{{"name": {name:?}, "text": {text:?}, "machine": {machine:?}}}"#);
    let built = json::parse(&tool::build(&CBackend, &request, root).unwrap()).unwrap();
    let files = built.get("files").expect("the files of the build");
    let J::Obj(files) = files else {
        panic!("{name}: the files are an object");
    };
    let (_, path) = files
        .iter()
        .find(|(file, _)| file.ends_with(".embedded.json"))
        .unwrap_or_else(|| panic!("{name}: no report file among the files"));
    std::fs::read_to_string(path.str().expect("a path")).unwrap()
}

/// What the library answers to every call of the fixture, as `(key, text)`: the report of each unit it writes, or the reason it
/// refuses the call.
fn found(machine: &str, root: &std::path::Path) -> Vec<(String, String)> {
    let state = Contract::parse(machine).unwrap().0;
    let calls = typed::calls()
        .into_iter()
        .chain(typed::finishing_calls())
        .chain([typed::eigh_values_32()]);
    let mut found = vec![];
    for call in calls {
        match typed::run_embedded(&call, &state) {
            Err(why) => found.push((format!("{}.refused", call.name), why)),
            Ok(answer) => {
                for (unit, held) in answer.units.iter().enumerate() {
                    for (place, one) in held.texts.iter().enumerate() {
                        let report = report_of(machine, &held.meta.name, &one.text, root);
                        found.push((format!("{}.{unit}.{place}", call.name), report));
                    }
                }
            }
        }
    }
    found
}

#[test]
fn the_finished_report_of_every_unit_the_embedded_c_library_builds_is_the_pinned_report() {
    let root = std::env::temp_dir().join(format!("aerie_embedded_reports_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let Some(machine) = machine_of(&root) else {
        return common::skipped(None, "the machine has no C compiler");
    };
    let found = found(&machine, &root);
    assert!(
        found.iter().any(|(key, _)| !key.ends_with(".refused")),
        "the library built no unit of the fixture"
    );
    pins::pinned(PINS, &pins::lines(found));
    std::fs::remove_dir_all(&root).unwrap();
}
