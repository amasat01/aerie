//! What each library takes from its own writer instead of deriving: the most lanes of a thread box a card may state is the
//! writer's number, and the macro a unit's fast entries are built under is the one the writer's answer names.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_cuda_lib::card::device_build;
use aerie_replay::Target;
use std::path::Path;

/// The text of the shipped document `name` of the library `library`.
fn shipped(library: &str, name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../backends")
        .join(library)
        .join("facts")
        .join(name);
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn a_host_card_stating_a_thread_box_over_its_writers_most_is_refused_naming_both_numbers() {
    let card = shipped("cpu", "build.json");
    let wide = card.replace(r#""float64": 16"#, r#""float64": 32"#);
    assert_ne!(card, wide);
    let why = aerie_cpu_lib::card::host_build(&wide, 16)
        .unwrap_err()
        .reason;
    assert!(
        why.contains("build.json")
            && why.contains("float64")
            && why.contains("32")
            && why.contains("16"),
        "{why}"
    );
    assert!(aerie_cpu_lib::card::host_build(&card, 16).is_ok());
    assert!(aerie_cpu_lib::card::host_build(&wide, 32).is_ok());
}

#[test]
fn a_device_box_row_over_its_writers_most_is_refused_naming_both_numbers() {
    let card = shipped("cuda", "cuda_build.json");
    let row = r#""rows": [{"cc": "7.5", "device": "x", "dtype": "float32", "lanes": 32}]"#;
    let wide = card.replacen(r#""rows": []"#, row, 1);
    assert_ne!(card, wide);
    let why = device_build(&wide, 16).unwrap_err().reason;
    assert!(why.contains("32") && why.contains("16"), "{why}");
    assert!(device_build(&card, 16).is_ok());
    assert!(device_build(&wide, 32).is_ok());
    let boxed = card.replacen(r#""float64": 16"#, r#""float64": 32"#, 1);
    let why = device_build(&boxed, 16).unwrap_err().reason;
    assert!(why.contains("float64") && why.contains("16"), "{why}");
}

/// The macro the device text gates its fast entries behind.
const GATE: &str = "HAWK_FAST_ENTRIES";

#[test]
fn the_fast_entry_define_of_a_unit_is_one_for_each_gate_its_text_names_however_often() {
    let (mut named, mut twice, mut defined) = (0, 0, 0);
    for call in typed::calls() {
        let mut request = typed::request_for(&call, Target::Device, true);
        request.settings.fast_entries = true;
        let Ok(answer) = typed::run(&call, &request) else {
            continue;
        };
        for unit in &answer.units {
            let mentions: usize = unit
                .texts
                .iter()
                .map(|t| t.text.matches(GATE).count())
                .sum();
            // the reference is the text itself: a text that holds the macro is built with it defined, once
            let wanted: Vec<(String, String)> = (mentions > 0)
                .then(|| ("cuda".to_string(), format!("{GATE}=1")))
                .into_iter()
                .collect();
            assert_eq!(unit.defines, wanted, "{}", unit.meta.name);
            named += usize::from(mentions > 0);
            twice += usize::from(mentions > 1);
            defined += unit.defines.len();
        }
    }
    assert!(
        named > 0 && twice > 0 && defined == named,
        "{named} {twice} {defined}"
    );
}
