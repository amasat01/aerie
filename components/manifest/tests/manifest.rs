//! The rules of a manifest, of a target id and of the roster, through the Rust functions and through the C face.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use aerie_manifest::{abi, manifest, roster, target};
use codec::json::{parse, J};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const ROW: &str = r#"{"request":"host","about":"a","entry":"host","format":"host"}"#;

/// A fresh folder holding `text` as its manifest.
fn folder_with(text: &str) -> PathBuf {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "aerie_manifest_{}_{}",
        std::process::id(),
        COUNT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("aerie.json"), text).unwrap();
    dir
}

/// The manifest text of an AERIE `name` with the target rows `rows`.
fn manifest_of(name: &str, rows: &[&str]) -> String {
    format!(
        r#"{{"name":"{name}","version":"0","targets":[{}]}}"#,
        rows.join(",")
    )
}

/// The refusal sentence for the manifest `text`.
fn refusal(text: &str) -> String {
    manifest::read(&folder_with(text)).unwrap_err()
}

/// A row stating the request `id`.
fn row(id: &str) -> String {
    ROW.replace("\"host\",\"about\"", &format!("\"{id}\",\"about\""))
}

/// The JSON list of the folders.
fn folders(list: &[&Path]) -> String {
    format!(
        "[{}]",
        list.iter()
            .map(|f| format!("{:?}", f.display().to_string()))
            .collect::<Vec<_>>()
            .join(",")
    )
}

#[test]
fn a_target_id_is_one_spelling_and_a_bad_one_is_refused_naming_it() {
    assert_eq!(target::canonical(" Ab-Cd ").unwrap(), "ab-cd");
    assert_eq!(target::canonical("a b_c d").unwrap(), "a-b-c-d");
    assert_eq!(target::canonical("Embedded_C").unwrap(), "embedded-c");
    assert_eq!(target::canonical("embedded--c").unwrap(), "embedded-c");
    // the dash is part of the id: the spelling without it is another id, not a spelling of this one
    assert_eq!(target::canonical("embeddedc").unwrap(), "embeddedc");
    for bad in ["Toy-X!", "", "9lives", "9x", "_-_", "x.y", "é", "-9"] {
        let why = target::canonical(bad).unwrap_err();
        assert!(
            why.starts_with(&format!(
                "the target id {} is not a target id",
                aerie_record::json::quote(bad)
            )),
            "{why}"
        );
    }
}

#[test]
fn a_backend_name_is_shown_with_dashes_and_the_machine_name_is_kept() {
    let checked = manifest::read(&folder_with(&manifest_of(
        "embedded_c",
        &[&row("embedded-c")],
    )))
    .unwrap();
    assert_eq!(checked.get("name").and_then(J::str), Some("embedded_c"));
    assert_eq!(checked.get("shown").and_then(J::str), Some("embedded-c"));
    assert_eq!(target::shown("toy_x"), "toy-x");
}

#[test]
fn a_manifest_that_is_unreadable_is_refused_naming_the_file() {
    let dir = std::env::temp_dir().join("aerie_manifest_absent");
    assert!(manifest::read(&dir)
        .unwrap_err()
        .contains("aerie_manifest_absent/aerie.json: no readable aerie.json"));
    assert!(refusal("{not json").contains("aerie.json: no readable aerie.json"));
}

#[test]
fn a_manifest_missing_a_member_or_stating_an_unknown_one_is_refused_naming_it() {
    for drop in ["name", "version", "targets"] {
        let mut object = parse(&manifest_of("m", &[ROW])).unwrap();
        if let J::Obj(pairs) = &mut object {
            pairs.to_mut().retain(|(k, _)| k != drop);
        }
        let why = refusal(&aerie_record::json::emit(&object));
        assert!(why.contains(&format!("the manifest lacks {drop}")), "{why}");
    }
    let extra = manifest_of("m", &[ROW]).replace("\"name\"", "\"overrides\":[],\"name\"");
    assert!(refusal(&extra).contains(
        "unknown manifest key 'overrides' (the keys are ['name', 'version', 'targets'])"
    ));
    let wings = manifest_of("m", &[ROW]).replace("\"name\"", "\"wings\":{},\"name\"");
    assert!(refusal(&wings).contains("a Python wing is refused"));
}

#[test]
fn a_target_row_states_how_it_is_entered_in_the_words_of_the_plan_and_no_other_member() {
    let target = ROW.replace("\"about\"", "\"target\":\"Host\",\"about\"");
    assert!(refusal(&manifest_of("m", &[&target])).contains("a target row states 'target'"));
    let device = ROW.replace("\"about\"", "\"device\":false,\"about\"");
    assert!(refusal(&manifest_of("m", &[&device])).contains("a target row states 'device'"));
    for word in ["Host", "gpu", ""] {
        let wrong = ROW.replace("\"entry\":\"host\"", &format!("\"entry\":\"{word}\""));
        let why = refusal(&manifest_of("m", &[&wrong]));
        assert!(
            why.contains(&format!("the target row member entry is '{word}'")),
            "{why}"
        );
    }
    let absent = ROW.replace("\"entry\":\"host\",", "");
    assert!(refusal(&manifest_of("m", &[&absent])).contains("target 'host' lacks entry"));
}

#[test]
fn a_target_row_stating_cut_is_refused_by_the_member() {
    for word in ["\"joins\"", "7"] {
        let cut = ROW.replace("\"entry\"", &format!("\"cut\":{word},\"entry\""));
        let why = refusal(&manifest_of("m", &[&cut]));
        assert!(
            why.contains("a target row states 'cut' (the members are ['request', 'about', 'entry', 'format']"),
            "{why}"
        );
    }
}

#[test]
fn a_target_row_missing_a_member_or_with_a_bad_or_repeated_id_is_refused() {
    let lacking = manifest_of("m", &[&ROW.replace("\"about\":\"a\",", "")]);
    assert!(refusal(&lacking).contains("target 'host' lacks about"));
    assert!(refusal(&manifest_of("m", &[&row("9x")]))
        .contains("the target request: the target id '9x' is not a target id"));
    let twice = refusal(&manifest_of("m", &[&row("ab-cd"), &row("Ab_Cd")]));
    assert!(
        twice
            .contains("aerie.json: the manifest states the target id 'ab-cd' in more than one row"),
        "{twice}"
    );
}

#[test]
fn a_checked_manifest_keeps_its_rows_with_the_request_in_its_canonical_spelling() {
    let dir = folder_with(&manifest_of("m", &[&row("Ab-Cd")]));
    let checked = manifest::read(&dir).unwrap();
    assert_eq!(checked.get("name").and_then(J::str), Some("m"));
    assert_eq!(
        checked.get("targets").unwrap().arr()[0]
            .get("request")
            .and_then(J::str),
        Some("ab-cd")
    );
    assert!(
        checked.get("targets").unwrap().arr()[0]
            .get("written")
            .is_none(),
        "one spelling: the request is the word a user reads"
    );
}

#[test]
fn a_manifest_stating_the_door_or_the_runtime_is_refused_as_an_unknown_member() {
    for (member, value) in [
        ("door", "11"),
        ("runtime", r#""eagle-door/1""#),
        ("runtime", "null"),
        ("door", r#""""#),
    ] {
        let stated = manifest_of("m", &[&row("host")])
            .replace("\"name\"", &format!("\"{member}\":{value},\"name\""));
        let why = refusal(&stated);
        assert!(
            why.contains(&format!("unknown manifest key '{member}'")),
            "{why}"
        );
    }
    let checked = manifest::read(&folder_with(&manifest_of("m", &[&row("host")]))).unwrap();
    assert!(checked.get("door").is_none() && checked.get("runtime").is_none());
}

#[test]
fn a_roster_isolates_a_refused_folder_and_refuses_two_aeries_serving_one_id() {
    let good = folder_with(&manifest_of("a", &[&row("host")]));
    let broken = folder_with("{not json");
    let out = parse(&roster::of_folders(&folders(&[&good, &broken])).unwrap()).unwrap();
    assert_eq!(out.get("aeries").unwrap().arr().len(), 1);
    assert!(out
        .get("refused")
        .unwrap()
        .get(&broken.display().to_string())
        .is_some());
    let other = folder_with(&manifest_of("b", &[&row("Host")]));
    let why = roster::of_folders(&folders(&[&good, &other])).unwrap_err();
    assert_eq!(why, "target 'host' is served by both 'a' and 'b'; keep one");
    let same_name = folder_with(&manifest_of("a", &[&row("host")]));
    assert!(roster::of_folders(&folders(&[&good, &same_name])).is_ok());
}

#[test]
fn a_roster_names_the_aerie_with_a_row_entered_on_the_host_and_none_without_one() {
    let source = folder_with(&manifest_of(
        "text",
        &[&row("c").replace(r#""entry":"host""#, r#""entry":"source""#)],
    ));
    let host = folder_with(&manifest_of("base", &[&row("host")]));
    let host_of = |list: &[&Path]| {
        let roster = parse(&roster::of_folders(&folders(list)).unwrap()).unwrap();
        roster.get("host").cloned().expect("the roster states host")
    };
    assert_eq!(host_of(&[&source, &host]).str(), Some("base"));
    let underscored = folder_with(&manifest_of("base_c", &[&row("host")]));
    let roster = parse(&roster::of_folders(&folders(&[&underscored])).unwrap()).unwrap();
    assert_eq!(roster.get("host").and_then(J::str), Some("base_c"));
    assert_eq!(roster.get("host_backend").and_then(J::str), Some("base-c"));
    assert!(matches!(host_of(&[&source]), J::Null));
    assert!(matches!(host_of(&[]), J::Null));
}

#[test]
fn a_target_in_any_spelling_resolves_and_an_unserved_one_lists_the_served_and_the_refused() {
    let good = folder_with(&manifest_of("first", &[&row("host")]));
    let broken = folder_with("{not json");
    let made = roster::of_folders(&folders(&[&good, &broken])).unwrap();
    assert_eq!(
        roster::serving(&made, " Host ").unwrap(),
        r#"{"id":"host","aerie":"first","backend":"first"}"#
    );
    let why = roster::serving(&made, "tpu").unwrap_err();
    let searched = format!("(searched: {}, {})", good.display(), broken.display());
    let head = format!("target 'tpu' is served by no backend found; the served targets are ('host',) {searched}; refused: ");
    assert!(why.starts_with(&head), "{why}");
    assert!(why.contains("aerie.json: no readable aerie.json"));
    let none = roster::of_folders("[]").unwrap();
    assert!(roster::serving(&none, "tpu")
        .unwrap_err()
        .ends_with("are none (searched: no folder)"));
    assert!(roster::serving(&made, "9x")
        .unwrap_err()
        .contains("is not a target id"));
}

#[test]
fn a_target_nobody_serves_lists_the_served_targets_as_their_manifests_write_them() {
    // the id a request resolves by is the canonical one; the words a user reads are the manifests' own
    let made = roster::of_folders(&folders(&[&folder_with(&manifest_of(
        "both",
        &[&row("host"), &row("embedded-c")],
    ))]))
    .unwrap();
    assert_eq!(
        roster::serving(&made, "Embedded_C").unwrap(),
        r#"{"id":"embedded-c","aerie":"both","backend":"both"}"#
    );
    let why = roster::serving(&made, "c").unwrap_err();
    assert!(
        why.contains("the served targets are ('host', 'embedded-c')"),
        "{why}"
    );
}

/// A row of `id` that states `retired` as its former request words.
fn row_retiring(id: &str, retired: &str) -> String {
    row(id).replace('}', &format!(r#","retired":{retired}}}"#))
}

#[test]
fn a_retired_request_word_is_refused_with_the_word_that_replaced_it_and_never_resolves() {
    let made = roster::of_folders(&folders(&[&folder_with(&manifest_of(
        "both",
        &[&row("host"), &row_retiring("embedded-c", r#"["c"]"#)],
    ))]))
    .unwrap();
    // the words are the manifest's: the refusal names the retired word and the request that replaced it, in any spelling of it
    for asked in ["c", " C "] {
        assert_eq!(
            roster::serving(&made, asked).unwrap_err(),
            r#"the target "c" is spelled "embedded-c": write targets=("embedded-c",) and options "embedded-c.<key>""#
        );
    }
    assert_eq!(
        roster::serving(&made, "embedded-c").unwrap(),
        r#"{"id":"embedded-c","aerie":"both","backend":"both"}"#
    );
}

#[test]
fn a_retired_word_that_is_no_target_id_or_that_a_target_serves_is_refused_when_the_roster_is_made()
{
    let no_id = folder_with(&manifest_of(
        "x",
        &[&row_retiring("embedded-c", r#"["9c"]"#)],
    ));
    let why = manifest::read(&no_id).unwrap_err();
    assert!(
        why.contains("the retired request words") && why.contains("is not a target id"),
        "{why}"
    );
    let not_list = folder_with(&manifest_of("y", &[&row_retiring("embedded-c", r#""c""#)]));
    let why = manifest::read(&not_list).unwrap_err();
    assert!(
        why.contains("retired is not a list of request words"),
        "{why}"
    );
    let served = folder_with(&manifest_of(
        "z",
        &[&row("c"), &row_retiring("embedded-c", r#"["c"]"#)],
    ));
    let why = roster::of_folders(&folders(&[&served])).unwrap_err();
    assert_eq!(
        why,
        "target 'c' is retired by 'z' and served by 'z'; keep one"
    );
}

/// A reply of the size the header states, empty.
fn reply() -> abi::ObReply {
    abi::ObReply {
        struct_size: u32::try_from(std::mem::size_of::<abi::ObReply>()).unwrap_or(0),
        n_parts: 0,
        code: std::ptr::null(),
        text: std::ptr::null(),
        len: 0,
        part_lens: [0; 4],
        keep: std::ptr::null_mut(),
    }
}

/// The status, code and text of a reply, then the reply released.
fn read(status: i32, mut reply: abi::ObReply) -> (i32, String, String) {
    // SAFETY: a written reply holds a NUL-terminated code and text until it is released below.
    let (code, text) = unsafe {
        (
            CStr::from_ptr(reply.code).to_string_lossy().into_owned(),
            CStr::from_ptr(reply.text).to_string_lossy().into_owned(),
        )
    };
    // SAFETY: the reply was written by this face and is released once.
    unsafe { abi::omf_release(&raw mut reply) };
    assert!(reply.text.is_null() && reply.keep.is_null());
    (status, code, text)
}

#[test]
fn the_c_face_writes_the_answer_or_the_refusal_into_a_reply_of_the_header_size_only() {
    let name = CString::new("Ab-Cd").unwrap_or_else(|e| panic!("{e}"));
    let bad = CString::new("9x").unwrap_or_else(|e| panic!("{e}"));
    let mut good = reply();
    // SAFETY: the name is NUL-terminated and the reply is this test's.
    let answered = unsafe { abi::omf_target_id(name.as_ptr(), &raw mut good) };
    assert_eq!(read(answered, good), (0, String::new(), "ab-cd".to_owned()));
    let mut refused = reply();
    // SAFETY: as above.
    let status = unsafe { abi::omf_target_id(bad.as_ptr(), &raw mut refused) };
    let (status, code, text) = read(status, refused);
    assert_eq!((status, code.as_str()), (1, "bad_request"));
    assert!(
        text.starts_with("the target id '9x' is not a target id"),
        "{text}"
    );
    let underscored = CString::new("embedded_c").unwrap_or_else(|e| panic!("{e}"));
    let mut said = reply();
    // SAFETY: as above.
    let status = unsafe { abi::omf_shown(underscored.as_ptr(), &raw mut said) };
    assert_eq!(
        read(status, said),
        (0, String::new(), "embedded-c".to_owned())
    );
    let mut other = reply();
    other.struct_size += 8;
    // SAFETY: as above; a reply of another size is not written.
    let status = unsafe { abi::omf_target_id(name.as_ptr(), &raw mut other) };
    assert_eq!(status, 2);
    assert!(other.text.is_null() && other.keep.is_null());
}

/// A row of `id` entered as `entry` (`host`, `device` or `source`).
fn row_entered(id: &str, entry: &str) -> String {
    row(id).replace(r#""entry":"host""#, &format!(r#""entry":"{entry}""#))
}

/// The roster of one AERIE holding a host row, a device row and a source row.
fn three_kinds() -> String {
    roster::of_folders(&folders(&[&folder_with(&manifest_of(
        "all",
        &[
            &row_entered("host", "host"),
            &row_entered("dev", "device"),
            &row_entered("c", "source"),
        ],
    ))]))
    .unwrap()
}

#[test]
fn a_device_row_answers_its_ordinal_and_a_host_or_source_row_answers_none() {
    let made = three_kinds();
    assert_eq!(
        roster::serving(&made, "dev:1").unwrap(),
        r#"{"id":"dev","aerie":"all","backend":"all","ordinal":1}"#
    );
    assert_eq!(
        roster::serving(&made, " Dev:0 ").unwrap(),
        r#"{"id":"dev","aerie":"all","backend":"all","ordinal":0}"#
    );
    assert_eq!(
        roster::serving(&made, "dev").unwrap(),
        r#"{"id":"dev","aerie":"all","backend":"all","ordinal":0}"#
    );
    for plain in ["host", "c"] {
        let answer = roster::serving(&made, plain).unwrap();
        assert!(!answer.contains("ordinal"), "{answer}");
    }
}

#[test]
fn a_place_that_is_no_ordinal_of_a_device_target_is_refused_naming_the_device_targets_served() {
    let made = three_kinds();
    let head = "the place '";
    let tail = "' is not '<target>:<ordinal>' of a device target (dev)";
    for bad in [
        "host:0",
        "c:0",
        "tpu:0",
        "dev:",
        "dev:x",
        "dev:-1",
        "dev:1.5",
        "dev:1:2",
        "dev:99999999999",
    ] {
        assert_eq!(
            roster::serving(&made, bad).unwrap_err(),
            format!("{head}{bad}{tail}")
        );
    }
    let no_device = roster::of_folders(&folders(&[&folder_with(&manifest_of(
        "only",
        &[&row("host")],
    ))]))
    .unwrap();
    assert_eq!(
        roster::serving(&no_device, "host:0").unwrap_err(),
        "the place 'host:0' is not '<target>:<ordinal>' of a device target (none is served)"
    );
    assert!(roster::serving(&made, "tpu")
        .unwrap_err()
        .starts_with("target 'tpu' is served by no backend found"));
}

#[test]
fn two_libraries_entering_host_memory_are_refused_by_name_in_the_order_searched() {
    let first = folder_with(&manifest_of("base", &[&row("host")]));
    let second = folder_with(&manifest_of("other", &[&row("host2")]));
    let why = roster::of_folders(&folders(&[&first, &second])).unwrap_err();
    assert_eq!(
        why,
        "two libraries enter host memory: base and other; remove one from the search path"
    );
    let device = folder_with(&manifest_of("dev", &[&row_entered("dev", "device")]));
    assert!(roster::of_folders(&folders(&[&first, &device])).is_ok());
}

/// A row of `id` entered as `entry` and of the class `class` (a lowercase word).
fn row_classed(id: &str, entry: &str, class: &str) -> String {
    row_entered(id, entry).replace(r#""entry""#, &format!(r#""class":"{class}","entry""#))
}

#[test]
fn a_row_states_its_class_as_one_lowercase_word() {
    let wrong = row_classed("host", "host", "Wide Class");
    let why = refusal(&manifest_of("m", &[&wrong]));
    assert!(
        why.contains("the target row member class is 'Wide Class'; it is one lowercase word"),
        "{why}"
    );
    let number = row("host").replace(r#""entry""#, r#""class":3,"entry""#);
    assert!(refusal(&manifest_of("m", &[&number])).contains("the target row member class is 3"));
    let kept = manifest::read(&folder_with(&manifest_of(
        "m",
        &[&row_classed("host", "host", "serial")],
    )))
    .unwrap();
    let rows = kept.get("targets").unwrap().arr();
    assert_eq!(rows[0].get("class").and_then(J::str), Some("serial"));
}

#[test]
fn a_class_word_resolves_to_the_one_target_of_that_class_and_two_of_one_class_are_refused_naming_both(
) {
    let one = roster::of_folders(&folders(&[&folder_with(&manifest_of(
        "all",
        &[
            &row_classed("host", "host", "serial"),
            &row_classed("gamma", "device", "gpu"),
            &row_entered("embedded-c", "source"),
        ],
    ))]))
    .unwrap();
    assert_eq!(
        roster::serving(&one, "gpu").unwrap(),
        r#"{"id":"gamma","aerie":"all","backend":"all","ordinal":0}"#
    );
    assert_eq!(
        roster::serving(&one, " GPU:1 ").unwrap(),
        r#"{"id":"gamma","aerie":"all","backend":"all","ordinal":1}"#
    );
    assert_eq!(
        roster::serving(&one, "serial").unwrap(),
        r#"{"id":"host","aerie":"all","backend":"all"}"#
    );
    // a class no target states is a target nobody serves, as any other word
    assert!(roster::serving(&one, "tpu")
        .unwrap_err()
        .contains("served by no backend"));
    let two = roster::of_folders(&folders(&[
        &folder_with(&manifest_of(
            "first",
            &[&row_classed("gamma", "device", "gpu")],
        )),
        &folder_with(&manifest_of(
            "second",
            &[&row_classed("delta", "device", "gpu")],
        )),
    ]))
    .unwrap();
    let why = roster::serving(&two, "gpu").unwrap_err();
    assert!(
        why.contains("'gamma'") && why.contains("'delta'") && why.contains("gpu"),
        "{why}"
    );
    // the exact ids still resolve
    assert!(roster::serving(&two, "delta")
        .unwrap()
        .contains(r#""id":"delta""#));
    assert!(roster::serving(&two, "gpu:0").is_err());
}
