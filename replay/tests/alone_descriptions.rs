//! The description of a target built alone lists the units and the members it listed before the answers of the targets of a build
//! were merged by plan: a unit the target writes no text for gains no entry of that target in a build of that one target, and no
//! member of any description is added or lost. The pins hold the names of the units and members, not their values.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod merge_input;
mod pins;
mod typed;
use aerie_lowering::lower::request::{KernelAnswer, UnitAnswer};
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};
use std::fmt::Write;

/// The device the answers are written for: one whose warp rows the card lists.
const ARCH: &str = "sm_75";
/// The file of the shapes, in `tests/data`.
const SHAPES: &str = "alone_description_shapes.txt";

/// The members of an object, none for any other value.
fn members_of(value: &Json) -> &[(String, Json)] {
    match value {
        Json::Obj(members) => members,
        _ => &[],
    }
}

/// The sorted names of an object's members.
fn names_of(value: &Json) -> String {
    let mut names: Vec<&str> = members_of(value).iter().map(|(n, _)| n.as_str()).collect();
    names.sort_unstable();
    names.join(",")
}

/// The description of a unit.
fn description_of(unit: &UnitAnswer) -> Option<Json> {
    unit.description
        .as_ref()
        .map(|text| Contract::parse(text).unwrap().0)
}

/// The units of the answer of one target built alone, with the members of each description and of each target entry in it.
fn shape_of(key: &str, answer: &str) -> String {
    let merged = aerie_lowering::lower::merge(&merge_input::input(&[key], &[answer])).unwrap();
    let alone = KernelAnswer::from_json(&merged).unwrap();
    let mut lines = vec![];
    for unit in &alone.units {
        let mut line = format!("{} texts={}", unit.meta.name, unit.texts.len());
        if let Some(description) = description_of(unit) {
            write!(line, " members={}", names_of(&description)).unwrap();
            if let Some(targets) = description.get("targets") {
                for (id, entry) in members_of(targets) {
                    write!(line, " {id}=[{}]", names_of(entry)).unwrap();
                }
            }
        }
        lines.push(line);
    }
    lines.join("\n")
}

#[test]
fn the_description_of_a_target_built_alone_lists_the_units_and_members_it_listed_before() {
    let mut calls = typed::calls();
    calls.push(typed::eigh_values_32());
    calls.extend(typed::finishing_calls());
    let mut found = vec![];
    for (at, call) in calls.into_iter().enumerate() {
        let device = typed::request_for(&call, Target::Device, true);
        let host = typed::request_for(&call, Target::Host, true);
        if let Ok(answer) = typed::run_on(&call, &device, Some(ARCH)) {
            found.push((
                format!("{at}.{}.cuda", call.name),
                shape_of("cuda", &answer.to_json()),
            ));
        }
        if let Ok(answer) = typed::run(&call, &host) {
            found.push((
                format!("{at}.{}.host", call.name),
                shape_of("host", &answer.to_json()),
            ));
        }
    }
    assert_ne!(found.len(), 0);
    pins::pinned(SHAPES, &pins::lines(found));
}
