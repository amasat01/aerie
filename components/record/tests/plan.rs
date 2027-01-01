//! The plan over the roster: the steps in target-id order, who links and loads; and the rows it refuses by name.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use aerie_record::plan::{plan, Plan};
use aerie_record::refusal::Kind;

/// A row of target `id` that enters as `entry`.
fn row(id: &str, entry: &str) -> String {
    format!(r#"{{"request":"{id}","entry":"{entry}","about":"a"}}"#)
}

/// The roster of the AERIEs `aeries`, each `(name, rows)`, as the manifest component answers it.
fn roster(aeries: &[(&str, &[String])]) -> String {
    let aeries: Vec<String> = aeries
        .iter()
        .map(|(name, rows)| {
            format!(
                r#"{{"name":"{name}","shown":"{}","version":"0","targets":[{}]}}"#,
                name.replace('_', "-"),
                rows.join(",")
            )
        })
        .collect();
    format!(
        r#"{{"aeries":[{}],"refused":{{}},"searched":[]}}"#,
        aeries.join(",")
    )
}

/// The usual roster: a device target, a host target, a source target.
fn usual() -> String {
    roster(&[
        ("lead", &[row("dev", "device")]),
        ("base", &[row("host", "host")]),
        ("text", &[row("src", "source")]),
    ])
}

/// The sentence the plan of `targets` over `roster` is refused with.
fn refusal(roster: &str, targets: &str) -> String {
    let why = plan(roster, targets).expect_err("refused");
    assert_eq!(why.kind, Kind::BadRequest);
    why.message
}

#[test]
fn a_plan_reads_back_what_it_writes() {
    let text = plan(&usual(), r#"["host","dev"]"#).unwrap();
    assert_eq!(Plan::from_json(&text).unwrap().to_json(), text);
}

#[test]
fn the_steps_are_in_target_id_order_whatever_the_order_asked() {
    let asked = plan(&usual(), r#"["host","src","dev"]"#).unwrap();
    assert_eq!(
        asked,
        concat!(
            r#"{"steps":[{"target":"dev","aerie":"lead","backend":"lead"},"#,
            r#"{"target":"host","aerie":"base","backend":"base"}],"#,
            r#""linker":"base","linker_backend":"base","loads":"base","loads_backend":"base","#,
            r#""alone":[{"target":"src","aerie":"text","backend":"text"}],"stored":true}"#
        )
    );
    assert_eq!(plan(&usual(), r#"["dev","src","host"]"#).unwrap(), asked);
}

#[test]
fn two_device_targets_are_refused_naming_both() {
    let two = roster(&[
        ("lead", &[row("dev", "device")]),
        ("other", &[row("dev3", "device"), row("host", "host")]),
    ]);
    assert_eq!(
        refusal(&two, r#"["host","dev","dev3"]"#),
        "the targets 'dev' (served by 'lead') and 'dev3' (served by 'other') both enter on the device; a build holds one device target"
    );
    // each alone is a plan
    assert!(plan(&two, r#"["host","dev"]"#).is_ok());
    assert!(plan(&two, r#"["host","dev3"]"#).is_ok());
}

#[test]
fn two_host_entries_are_refused_naming_both() {
    let two = roster(&[("one", &[row("h1", "host")]), ("two", &[row("h2", "host")])]);
    assert_eq!(
        refusal(&two, r#"["h1","h2"]"#),
        "the targets 'h1' (served by 'one') and 'h2' (served by 'two') both enter on the host; one step of a build does"
    );
}

#[test]
fn without_a_host_step_the_device_step_links_and_loads() {
    let read = Plan::from_json(&plan(&usual(), r#"["dev"]"#).unwrap()).unwrap();
    assert_eq!(read.steps[0].target, "dev");
    assert_eq!(read.linker, "lead");
    assert_eq!(read.loads.as_deref(), Some("lead"));
}

#[test]
fn a_build_of_source_rows_alone_has_them_as_steps_linked_by_their_library_and_loaded_by_none() {
    let text = plan(&usual(), r#"["src"]"#).unwrap();
    assert_eq!(
        text,
        r#"{"steps":[{"target":"src","aerie":"text","backend":"text"}],"linker":"text","linker_backend":"text","loads":null,"loads_backend":null,"alone":[],"stored":false}"#
    );
}

#[test]
fn source_rows_asked_with_linked_rows_stay_alone_and_the_build_is_stored() {
    let text = plan(&usual(), r#"["src","host"]"#).unwrap();
    assert!(
        text.contains(
            r#""alone":[{"target":"src","aerie":"text","backend":"text"}],"stored":true"#
        ),
        "{text}"
    );
}

#[test]
fn rows_and_asks_outside_the_rules_are_refused_by_name() {
    let no_entry = roster(&[("one", &[r#"{"request":"h"}"#.to_string()])]);
    assert_eq!(
        refusal(&no_entry, r#"["h"]"#),
        "the row of target 'h' (served by 'one') states no entry"
    );
    let bad = roster(&[("one", &[row("h", "remote")])]);
    assert_eq!(
        refusal(&bad, r#"["h"]"#),
        "the row of target 'h' (served by 'one') states entry 'remote'; a row enters as host, device or source"
    );
    assert_eq!(
        refusal(&usual(), r#"["nowhere"]"#),
        "target 'nowhere' is served by no backend found; the served targets are ('dev', 'host', 'src') (searched: no folder)"
    );
    assert_eq!(refusal(&usual(), "[]"), "a plan is asked for no target");
    assert_eq!(
        refusal(&usual(), r#"["dev","dev"]"#),
        "target 'dev' is asked twice"
    );
    assert_eq!(
        refusal(&usual(), r#"{"t":1}"#),
        "the targets are not a JSON list of target ids"
    );
}

#[test]
fn a_plan_states_each_backend_as_its_machine_name_and_as_the_word_a_user_reads() {
    let usual = roster(&[
        ("lead_c", &[row("dev", "device")]),
        ("base_c", &[row("host", "host")]),
    ]);
    let text = plan(&usual, r#"["host","dev"]"#).unwrap();
    let read = Plan::from_json(&text).unwrap();
    assert_eq!(read.linker, "base_c");
    assert_eq!(read.linker_backend, "base-c");
    assert_eq!(read.loads_backend.as_deref(), Some("base-c"));
    assert_eq!(read.steps[0].aerie, "lead_c");
    assert_eq!(read.steps[0].backend, "lead-c");
}

#[test]
fn a_row_of_an_aerie_that_states_no_shown_name_is_refused_by_name() {
    let bare = r#"{"aeries":[{"name":"lead","version":"0","targets":[{"request":"dev","entry":"device","about":"a"}]}],"refused":{},"searched":[]}"#;
    let why = plan(bare, r#"["dev"]"#).expect_err("refused");
    assert!(why.message.contains("shown"), "{}", why.message);
}

#[test]
fn a_plan_stating_a_member_outside_its_record_is_refused_by_the_member() {
    let step = r#"{"target":"h","aerie":"b","backend":"b"}"#;
    let text = |step: &str| {
        format!(
            r#"{{"steps":[{step}],"linker":"b","linker_backend":"b","loads":"b","loads_backend":"b","alone":[],"stored":true}}"#
        )
    };
    assert!(Plan::from_json(&text(step)).is_ok());
    for (stated, named) in [
        (
            r#","companions":[],"follows":null}"#,
            "'companions', 'follows'",
        ),
        (r#","follows":"h"}"#, "'follows'"),
    ] {
        let why = Plan::from_json(&text(&step.replace('}', stated))).expect_err("refused");
        assert_eq!(
            why.message,
            format!("a step of the plan states {named}; a step states target, aerie and backend")
        );
    }
    let why = Plan::from_json(&text(step).replace(r#""stored""#, r#""order":"h","stored""#))
        .expect_err("refused");
    assert_eq!(
        why.message,
        "the plan states 'order'; a plan states steps, linker, linker_backend, loads, loads_backend, alone and stored"
    );
}
