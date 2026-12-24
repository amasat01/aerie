//! The unit description: it reads back what it writes, before and after a build, and refuses by name what it does not state.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use aerie_record::description::Description;
use aerie_record::refusal::Kind;

/// The sentence `text` is refused with as a description.
fn refusal(text: &str) -> String {
    let why = Description::from_json(text).expect_err("refused");
    assert_eq!(why.kind, Kind::BadRequest);
    why.message
}

/// `text` with its first `from` replaced by `to`, which must be present.
fn edited(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "{from} is in {text}");
    text.replacen(from, to, 1)
}

#[test]
fn a_description_reads_back_what_it_writes_before_and_after_a_build() {
    let stage = common::description("step_1", "lib", &["host"], None);
    let mut unit = common::description("step", "lib", &["host", "other"], Some(stage));
    let before = unit.to_json();
    assert_eq!(Description::from_json(&before).unwrap().to_json(), before);
    unit.targets[0].1.built = Some(common::built());
    let after = unit.to_json();
    assert_ne!(after, before);
    let read = Description::from_json(&after).unwrap();
    assert_eq!(read.to_json(), after);
    assert_eq!(read.address_bytes, 4);
    assert_eq!(read.loads, "lib");
    assert_eq!(read.targets[0].1.built.as_ref().unwrap().format, "object");
    assert!(read.targets[1].1.built.is_none());
}

#[test]
fn a_description_states_the_added_members_after_the_kept_ones() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    let tail = r#""digest":"#;
    let added = &text[text.find(tail).unwrap()..];
    let order: Vec<usize> = ["address_bytes", "reads_first", "planes", "loads", "targets"]
        .iter()
        .map(|m| added.find(&format!("\"{m}\":")).unwrap())
        .collect();
    assert!(order.windows(2).all(|w| w[0] < w[1]), "{added}");
    assert!(text.contains(r#""targets":{"host":{"entry":"k_entry","box":{"axis":0,"T":128,"stride":1},"steps_reverse":null,"facts":{"compiler":"cc 1","image_size":4096}}}"#), "{text}");
}

#[test]
fn a_zero_seven_sidecar_is_refused_naming_the_unit_and_its_schema_version() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    let planted = edited(&text, r#""kernel":"#, r#""schema_version":3,"kernel":"#);
    assert_eq!(
        refusal(&planted),
        "unit 'k' states schema_version 3: a 0.7 sidecar; this release reads unit descriptions of schema v2; build again"
    );
}

#[test]
fn a_team_plane_member_nobody_defined_is_refused_by_name() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    for word in ["width", "count"] {
        let sentence = format!(
            "'{word}' is not a member of a team plane (a team plane states dtype, size, layout, keys, per_target, once, fill)"
        );
        let planted = edited(
            &text,
            r#""kernel":"#,
            &format!(r#""team_planes":{{"p":{{"dtype":"f32","{word}":4}}}},"kernel":"#),
        );
        assert_eq!(refusal(&planted), sentence);
    }
}

#[test]
fn a_member_the_description_does_not_state_is_refused_by_name() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    for gone in [
        "format",
        "exec_targets",
        "host_entry",
        "index_bytes",
        "steps_reverse_table",
        "tool",
    ] {
        let planted = edited(&text, r#""kernel":"#, &format!(r#""{gone}":1,"kernel":"#));
        assert_eq!(
            refusal(&planted),
            format!("'{gone}' is not a member of a unit description")
        );
    }
}

#[test]
fn a_stage_description_is_held_to_the_same_members() {
    let stage = common::description("k_1", "lib", &["host"], None);
    let text = common::description("k", "lib", &["host"], Some(stage)).to_json();
    let planted = edited(
        &text,
        r#""stages":[{"kernel":"k_1","description":{"exec_access""#,
        r#""stages":[{"kernel":"k_1","description":{"pattern":"pure","exec_access""#,
    );
    assert_eq!(
        refusal(&planted),
        "'pattern' is not a member of a unit description"
    );
}

#[test]
fn a_stage_that_states_no_description_is_refused() {
    let stage = common::description("k_1", "lib", &["host"], None);
    let text = common::description("k", "lib", &["host"], Some(stage)).to_json();
    let planted = edited(
        &text,
        r#""stages":[{"kernel":"k_1","description":"#,
        r#""stages":[{"kernel":"k_1","held":"#,
    );
    assert_eq!(
        refusal(&planted),
        "a unit description's stage states no description"
    );
}

#[test]
fn a_box_under_launch_is_refused_naming_its_place() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    let planted = edited(
        &text,
        r#""launch":{"group":1"#,
        r#""launch":{"box":null,"group":1"#,
    );
    assert_eq!(
        refusal(&planted),
        "a unit description's launch states no box: a target's box is targets.<id>.box"
    );
}

#[test]
fn an_address_width_other_than_four_or_eight_bytes_is_refused() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    for bad in ["2", "6", "\"4\""] {
        let planted = edited(
            &text,
            r#""address_bytes":4"#,
            &format!(r#""address_bytes":{bad}"#),
        );
        assert_eq!(
            refusal(&planted),
            format!("a unit description's address_bytes is 4 or 8, not {bad}")
        );
    }
}

#[test]
fn an_absent_added_member_is_refused_by_name() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    let planted = edited(&text, r#","loads":"lib""#, "");
    assert_eq!(refusal(&planted), "a unit description states 'loads'");
}

#[test]
fn unsorted_plane_lists_are_refused() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    let planted = edited(
        &text,
        r#""planes":["gx","n","x"]"#,
        r#""planes":["x","gx","n"]"#,
    );
    assert_eq!(
        refusal(&planted),
        "a unit description's planes are sorted and unique: ['x', 'gx', 'n']"
    );
}

#[test]
fn a_target_record_with_part_of_the_build_members_is_refused() {
    let mut unit = common::description("k", "lib", &["host"], None);
    unit.targets[0].1.built = Some(common::built());
    let text = unit.to_json();
    let planted = edited(&text, r#","measured":{"registers":32}"#, "");
    assert_eq!(
        refusal(&planted),
        "the description of target 'host' states format, figures, measured, stated, seconds and complaint together or none of them"
    );
    let planted = edited(
        &text,
        r#""format":"object","#,
        r#""image":1,"format":"object","#,
    );
    assert_eq!(
        refusal(&planted),
        "'image' is not a member of the description of target 'host'"
    );
}

#[test]
fn a_plane_named_twice_is_refused() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    let planted = edited(
        &text,
        r#""planes":["gx","n","x"]"#,
        r#""planes":["gx","gx","n"]"#,
    );
    assert_eq!(
        refusal(&planted),
        "a unit description's planes are sorted and unique: ['gx', 'gx', 'n']"
    );
}

#[test]
fn the_launch_a_target_fixes_reads_back_and_a_target_that_fixes_none_states_nothing() {
    let mut unit = common::description("k", "lib", &["gpu", "host"], None);
    let before = unit.to_json();
    assert!(
        !before.contains("\"team\"") && !before.contains("\"block\":256"),
        "{before}"
    );
    unit.targets[0].1.block = codec::json::parse("256").unwrap();
    unit.targets[0].1.team = codec::json::parse(r#"{"threads":256,"lanes":8,"warps":1}"#).unwrap();
    let text = unit.to_json();
    assert_eq!(text.matches("\"block\":256").count(), 1, "{text}");
    let read = Description::from_json(&text).unwrap();
    assert_eq!(read.to_json(), text);
    assert!(matches!(read.targets[1].1.block, codec::json::J::Null));
    assert_eq!(read.targets[0].1.team, unit.targets[0].1.team);
}

#[test]
fn an_eight_byte_address_width_reads_back() {
    let mut unit = common::description("k", "lib", &["host"], None);
    unit.address_bytes = 8;
    let text = unit.to_json();
    assert!(text.contains(r#""address_bytes":8"#), "{text}");
    let read = Description::from_json(&text).unwrap();
    assert_eq!(read.address_bytes, 8);
    assert_eq!(read.to_json(), text);
}

#[test]
fn a_member_stated_twice_is_refused_by_name() {
    let text = common::description("k", "lib", &["host"], None).to_json();
    let planted = edited(&text, r#""kernel":"k","#, r#""kernel":"k","kernel":"k2","#);
    assert_eq!(
        refusal(&planted),
        "the member 'kernel' is stated twice in a unit description"
    );
    let planted = edited(
        &text,
        r#""facts":{"compiler":"cc 1","#,
        r#""facts":{"compiler":"cc 1","compiler":"cc 2","#,
    );
    assert_eq!(
        refusal(&planted),
        "the member 'compiler' is stated twice in a unit description"
    );
}
