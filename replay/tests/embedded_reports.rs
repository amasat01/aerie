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
use aether_contract::json::{Contract, Json};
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

/// The answer of the build of the unit `name` whose text is `text`, or the reason the library refuses it.
fn build_of(
    machine: &str,
    name: &str,
    text: &str,
    root: &std::path::Path,
) -> Result<String, String> {
    let request = format!(r#"{{"name": {name:?}, "text": {text:?}, "machine": {machine:?}}}"#);
    tool::build(&CBackend, &request, root).map_err(|why| why.to_string())
}

/// The name and the text of the first two units the library writes for the fixture's calls, as the C writer answered them.
fn written_pair(machine: &str) -> [(String, Json); 2] {
    let state = Contract::parse(machine).unwrap().0;
    let mut written = typed::calls()
        .into_iter()
        .filter_map(|call| typed::run_embedded(&call, &state).ok())
        .flat_map(|answer| {
            answer.units.into_iter().flat_map(|held| {
                let name = held.meta.name.clone();
                held.texts
                    .into_iter()
                    .map(move |one| (name.clone(), Contract::parse(&one.text).unwrap().0))
            })
        });
    [written.next().unwrap(), written.next().unwrap()]
}

/// `text` with its member `key` replaced by `value`.
fn with_member(text: &Json, key: &str, value: &Json) -> Json {
    let Json::Obj(members) = text else {
        panic!("a unit text is an object");
    };
    Json::Obj(
        members
            .iter()
            .map(|(k, v)| (k.clone(), if k == key { value.clone() } else { v.clone() }))
            .collect(),
    )
}

/// The C source of `text` with `line` added at its end.
fn source_with(text: &Json, line: &str) -> Json {
    let source = text.get("c").and_then(Json::str).unwrap().to_string();
    with_member(text, "c", &Json::Str(source + line))
}

/// A machine answer of the library and a store folder of the test's own, or none when the machine has no C compiler.
fn bench(test: &str) -> Option<(String, std::path::PathBuf)> {
    let root = std::env::temp_dir().join(format!("aerie_embedded_{test}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    machine_of(&root).map(|machine| (machine, root))
}

#[test]
fn a_text_with_a_banned_form_and_the_report_of_another_text_is_refused() {
    let Some((machine, root)) = bench("forged") else {
        return common::skipped(None, "the machine has no C compiler");
    };
    let [(name, text), (_, other)] = written_pair(&machine);
    let forged = source_with(&text, "extern volatile int forged_flag;\n");
    for report in [other.get("report").unwrap().clone(), Json::Obj(vec![])] {
        let built = build_of(
            &machine,
            &name,
            &with_member(&forged, "report", &report).to_text(),
            &root,
        );
        let why = built.expect_err("a text whose report audited another text is built");
        assert!(
            why.contains(&format!("{name}: the")) && why.contains("its audit read"),
            "{why}"
        );
    }
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_text_with_a_banned_form_and_its_own_digest_stated_is_refused_by_the_audit_of_the_build() {
    let Some((machine, root)) = bench("restated") else {
        return common::skipped(None, "the machine has no C compiler");
    };
    let [(name, text), _] = written_pair(&machine);
    let forged = source_with(&text, "extern volatile int forged_flag;\n");
    let digest = codec::sha256::hex(forged.get("c").and_then(Json::str).unwrap().as_bytes());
    let report = text.get("report").unwrap();
    let audit = report.get("audit").unwrap();
    let stated = with_member(audit.get("sha256").unwrap(), "c", &Json::Str(digest));
    let report = with_member(report, "audit", &with_member(audit, "sha256", &stated));
    let restated = with_member(&forged, "report", &report).to_text();
    let why = build_of(&machine, &name, &restated, &root).expect_err(
        "a text with a banned form is built when its report states the text's own digest",
    );
    assert!(
        why.contains(&format!(
            "{name}: the text holds a form the C writer's audit refuses"
        )),
        "{why}"
    );
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_text_changed_by_one_byte_after_its_audit_is_refused() {
    let Some((machine, root)) = bench("stale") else {
        return common::skipped(None, "the machine has no C compiler");
    };
    let [(name, text), _] = written_pair(&machine);
    let stale = source_with(&text, " ").to_text();
    let why = build_of(&machine, &name, &stale, &root).expect_err("a changed text is built");
    assert!(why.contains("the c text its audit read"), "{why}");
    let header = text.get("h").and_then(Json::str).unwrap().to_string() + " ";
    let stale = with_member(&text, "h", &Json::Str(header)).to_text();
    let why = build_of(&machine, &name, &stale, &root).expect_err("a changed header is built");
    assert!(why.contains("the h text its audit read"), "{why}");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_report_whose_audit_states_no_digest_is_refused() {
    let Some((machine, root)) = bench("undigested") else {
        return common::skipped(None, "the machine has no C compiler");
    };
    let [(name, text), _] = written_pair(&machine);
    let Some(Json::Obj(report)) = text.get("report") else {
        panic!("{name}: the writer's report is an object");
    };
    let bare = Json::Obj(vec![("hits".into(), Json::Arr(vec![]))]);
    let report = with_member(&Json::Obj(report.clone()), "audit", &bare);
    let undigested = with_member(&text, "report", &report).to_text();
    let why =
        build_of(&machine, &name, &undigested, &root).expect_err("an undigested report is built");
    assert!(why.contains("states no digest"), "{why}");
    let built = build_of(&machine, &name, &text.to_text(), &root);
    assert!(
        built.is_ok(),
        "{name}: the writer's own pair is refused: {built:?}"
    );
    std::fs::remove_dir_all(&root).unwrap();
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
