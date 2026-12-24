//! The plan over the roster: who lowers first, who follows, who links and loads; and the rows it refuses by name.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use aerie_record::plan::{plan, Plan};
use aerie_record::refusal::Kind;

/// A row of target `id` that `cut`s and enters as `entry`.
fn row(id: &str, cut: &str, entry: &str) -> String {
    format!(r#"{{"request":"{id}","cut":"{cut}","entry":"{entry}","about":"a"}}"#)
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

/// The usual roster: a leading device target, a host target, a second device target that follows, a source target.
fn usual() -> String {
    roster(&[
        ("lead", &[row("dev", "leads", "device")]),
        (
            "base",
            &[
                row("host", "follows", "host"),
                row("dev2", "follows", "device"),
            ],
        ),
        ("text", &[row("src", "follows", "source")]),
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
    let text = plan(&usual(), r#"["host","dev","dev2"]"#).unwrap();
    assert_eq!(Plan::from_json(&text).unwrap().to_json(), text);
}

#[test]
fn the_leader_is_the_first_step_and_the_others_follow_it_in_the_order_asked() {
    let text = plan(&usual(), r#"["host","src","dev","dev2"]"#).unwrap();
    assert_eq!(
        text,
        concat!(
            r#"{"steps":[{"target":"dev","aerie":"lead","backend":"lead","companions":["host","dev2"],"follows":null},"#,
            r#"{"target":"host","aerie":"base","backend":"base","companions":["dev","dev2"],"follows":"dev"},"#,
            r#"{"target":"dev2","aerie":"base","backend":"base","companions":["dev","host"],"follows":"dev"}],"#,
            r#""linker":"base","linker_backend":"base","loads":"base","loads_backend":"base","#,
            r#""alone":[{"target":"src","aerie":"text","backend":"text"}],"stored":true}"#
        )
    );
}

#[test]
fn a_plan_with_two_leading_rows_is_refused_naming_both() {
    let two = roster(&[
        ("lead", &[row("dev", "leads", "device")]),
        (
            "other",
            &[
                row("dev3", "leads", "device"),
                row("host", "follows", "host"),
            ],
        ),
    ]);
    assert_eq!(
        refusal(&two, r#"["host","dev","dev3"]"#),
        "the targets 'dev' (served by 'lead') and 'dev3' (served by 'other') both lead; one step of a build leads"
    );
    // each alone is a plan
    assert!(plan(&two, r#"["host","dev"]"#).is_ok());
    assert!(plan(&two, r#"["host","dev3"]"#).is_ok());
}

#[test]
fn two_host_entries_are_refused_naming_both() {
    let two = roster(&[
        ("one", &[row("h1", "follows", "host")]),
        ("two", &[row("h2", "follows", "host")]),
    ]);
    assert_eq!(
        refusal(&two, r#"["h1","h2"]"#),
        "the targets 'h1' (served by 'one') and 'h2' (served by 'two') both enter on the host; one step of a build does"
    );
}

#[test]
fn without_a_host_step_the_first_step_links_and_loads() {
    let text = plan(&usual(), r#"["dev2","dev"]"#).unwrap();
    let read = Plan::from_json(&text).unwrap();
    assert_eq!(read.steps[0].target, "dev");
    assert_eq!(read.linker, "lead");
    assert_eq!(read.loads.as_deref(), Some("lead"));
}

#[test]
fn without_a_leader_every_step_follows_none_in_the_order_asked() {
    let text = plan(&usual(), r#"["dev2","host"]"#).unwrap();
    let read = Plan::from_json(&text).unwrap();
    let order: Vec<(&str, Option<&str>)> = read
        .steps
        .iter()
        .map(|s| (s.target.as_str(), s.follows.as_deref()))
        .collect();
    assert_eq!(order, [("dev2", None), ("host", None)]);
    assert_eq!(read.linker, "base");
}

#[test]
fn a_build_of_source_rows_alone_has_them_as_steps_linked_by_their_library_and_loaded_by_none() {
    let text = plan(&usual(), r#"["src"]"#).unwrap();
    assert_eq!(
        text,
        r#"{"steps":[{"target":"src","aerie":"text","backend":"text","companions":[],"follows":null}],"linker":"text","linker_backend":"text","loads":null,"loads_backend":null,"alone":[],"stored":false}"#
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
    let no_cut = roster(&[("one", &[r#"{"request":"h","entry":"host"}"#.to_string()])]);
    assert_eq!(
        refusal(&no_cut, r#"["h"]"#),
        "the row of target 'h' (served by 'one') states no cut"
    );
    let bad = roster(&[("one", &[row("h", "joins", "host")])]);
    assert_eq!(
        refusal(&bad, r#"["h"]"#),
        "the row of target 'h' (served by 'one') states cut 'joins'; a row leads or follows"
    );
    let bad = roster(&[("one", &[row("h", "follows", "remote")])]);
    assert_eq!(
        refusal(&bad, r#"["h"]"#),
        "the row of target 'h' (served by 'one') states entry 'remote'; a row enters as host, device or source"
    );
    assert_eq!(
        refusal(&usual(), r#"["nowhere"]"#),
        "target 'nowhere' is served by no backend found; the served targets are ('dev', 'host', 'dev2', 'src') (searched: no folder)"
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
        ("lead_c", &[row("dev", "leads", "device")]),
        ("base_c", &[row("host", "follows", "host")]),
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
    let bare = r#"{"aeries":[{"name":"lead","version":"0","targets":[{"request":"dev","cut":"leads","entry":"device","about":"a"}]}],"refused":{},"searched":[]}"#;
    let why = plan(bare, r#"["dev"]"#).expect_err("refused");
    assert!(why.message.contains("shown"), "{}", why.message);
}
