//! The texts the lowering writes are pinned: the set text of every answer of the fixture's calls, and the text of every unit the
//! device writes as a warp per lane. A change to any of them fails here and is a decision, never a side effect.
//!
//! Each pin is one line of a file of `tests/data`: a key naming where the text came from and the SHA-256 of the text. To record
//! the files again after a stated change, run this test with `AERIE_RECORD_PINS=1`; the files are written by the test, never by hand.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod pins;
mod typed;
use aerie_lowering::lower::request::{KernelAnswer, WideForm};
use aerie_lowering::lower::set_text;
use aerie_lowering::lower::unit_meta::Wire;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};

/// The architecture a device is stated to have where its card rows decide the form.
const ARCH: &str = "sm_75";

/// The file of the set text pins, in `tests/data`.
const SET_PINS: &str = "set_text_digests.txt";
/// The file of the warp unit text pins, in `tests/data`.
const WARP_PINS: &str = "warp_text_digests.txt";

/// Every call of the fixture with the architecture its device is stated to have (`None`: the host calls and the device calls
/// every file sweeps, whose device states none).
fn corpus() -> Vec<(typed::Call, Option<&'static str>)> {
    let plain = typed::calls().into_iter().map(|call| (call, None));
    let stated = typed::finishing_calls()
        .into_iter()
        .chain([typed::eigh_values_32()])
        .map(|call| (call, Some(ARCH)));
    plain.chain(stated).collect()
}

/// The answer of the library of the call's own target, asked for the texts of a set.
fn answer_of(call: &typed::Call, arch: Option<&str>) -> KernelAnswer {
    match arch {
        None => typed::lowered(call, false),
        Some(arch) => {
            let request = typed::request_for(call, Target::Device, false);
            typed::run_on(call, &request, Some(arch)).unwrap()
        }
    }
}

/// The input of the set text over the units of one answer.
fn input(answer: &KernelAnswer) -> String {
    let units = answer.units.iter().map(|u| u.meta.put()).collect();
    let counts = vec![Json::Num(answer.units.len().to_string())];
    Json::Obj(vec![
        ("units".into(), Json::Arr(units)),
        ("answers".into(), Json::Arr(counts)),
    ])
    .to_text()
}

#[test]
fn the_set_text_of_every_answer_of_the_fixture_is_the_pinned_text() {
    let mut found = vec![];
    for (call, arch) in corpus() {
        let text = set_text(&input(&answer_of(&call, arch))).expect("the set text");
        found.push((format!("{}.{}", call.name, arch.unwrap_or("-")), text));
    }
    assert!(found.len() > 30, "{} set texts", found.len());
    pins::pinned(SET_PINS, &pins::lines(found));
}

/// The record of the unit's target `cuda` states a team exactly when the device wrote the unit as a warp per lane.
fn is_warp_unit(unit: &aerie_lowering::lower::request::UnitAnswer) -> bool {
    let description = Contract::parse(&unit.description.clone().unwrap())
        .unwrap()
        .0;
    description
        .get("targets")
        .and_then(|t| t.get("cuda"))
        .and_then(|t| t.get("team"))
        .is_some()
}

#[test]
fn the_text_of_every_unit_the_device_writes_as_a_warp_per_lane_is_the_pinned_text() {
    let mut found = vec![];
    for (call, _) in corpus() {
        for arch in [None, Some(ARCH)] {
            for form in [WideForm::Auto, WideForm::Team] {
                let mut request = typed::request_for(&call, Target::Device, false);
                request.settings.wide_form = form;
                let Ok(answer) = typed::run_on(&call, &request, arch) else {
                    continue;
                };
                for (unit, held) in answer.units.iter().enumerate() {
                    if !is_warp_unit(held) {
                        continue;
                    }
                    for (place, one) in held.texts.iter().enumerate() {
                        let key = format!(
                            "{}.{}.{form:?}.{unit}.{place}",
                            call.name,
                            arch.unwrap_or("-")
                        );
                        found.push((key, one.text.clone()));
                    }
                }
            }
        }
    }
    found.sort();
    found.dedup();
    assert!(!found.is_empty(), "no unit of the fixture is a warp unit");
    pins::pinned(WARP_PINS, &pins::lines(found));
}

#[test]
fn a_host_text_is_written_for_the_machine_the_replay_states_not_the_one_that_runs_it() {
    // the writer checks each row of a tile against the bytes of the stated vector set: 128 for the replay's neon, 64 for an avx2 host
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "walker_host")
        .expect("the fixture has walker_host");
    let answer = typed::lowered(&call, false);
    let text = &answer.units[0].texts[0].text;
    let bound = |name: &str| {
        text.lines()
            .find(|l| l.contains(&format!("host scratch: {name} is larger")))
            .unwrap_or_else(|| panic!("no size check of {name}"))
            .to_string()
    };
    assert!(
        bound("hawk_rc0").contains("<= 128,"),
        "{}",
        bound("hawk_rc0")
    );
}
