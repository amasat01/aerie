//! The merge of the libraries' answers of one build, over every kernel of the fixture (`tests/data/typed_calls.jsonl`): the device
//! library leads and states the record the host lowers to, the host library lowers beside it, and the door joins the two answers
//! into the one a single library serving both targets would give. The reference is that property itself: every kernel lowers for
//! both targets, the join keeps each library's own record of every unit under the id of its target, and the join does not depend on
//! the order the answers are handed over in.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod merge_input;
mod pins;
mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_lowering::lower::unit_meta::TargetRecord;
use aerie_replay::Target;

/// The answers of the two libraries to the call, device first.
fn both(call: &typed::Call) -> (KernelAnswer, KernelAnswer) {
    let lead = typed::request_for(call, Target::Device, false);
    let device =
        typed::run(call, &lead).unwrap_or_else(|why| panic!("{}: device: {why}", call.name));
    let beside = typed::request_for(call, Target::Host, false);
    let host = typed::run(call, &beside).unwrap_or_else(|why| panic!("{}: host: {why}", call.name));
    (device, host)
}

#[test]
fn every_call_of_the_fixture_merges_for_any_order_of_answers() {
    let calls = typed::calls();
    assert!(
        calls.len() >= 25,
        "the fixture shrank to {} calls",
        calls.len()
    );
    for call in &calls {
        let (device, host) = both(call);
        let (d_text, h_text) = (device.to_json(), host.to_json());
        let order = ["cuda", "host"];
        let device_first = merge_input::input(&order, &[&d_text, &h_text]);
        let host_first = merge_input::input(&order, &[&h_text, &d_text]);
        let merged = aerie_lowering::lower::merge(&device_first)
            .unwrap_or_else(|why| panic!("{}: merge: {}", call.name, why.reason));
        let swapped = aerie_lowering::lower::merge(&host_first)
            .unwrap_or_else(|why| panic!("{}: merge, host first: {}", call.name, why.reason));
        assert_eq!(
            merged, swapped,
            "{}: the order of the answers shows",
            call.name
        );
        let merged = KernelAnswer::from_json(&merged).expect("the merged answer reads");
        let alone = typed::lowered(call, false);
        assert_eq!(merged.units.len(), alone.units.len(), "{}", call.name);
        for (unit, (d, h)) in merged
            .units
            .iter()
            .zip(device.units.iter().zip(&host.units))
        {
            let name = &unit.meta.name;
            let ids = |records: &[aerie_lowering::lower::unit_meta::TargetRecord]| -> Vec<String> {
                records.iter().map(|r| r.key.clone()).collect()
            };
            assert_eq!(*name, h.meta.name, "{}", call.name);
            assert_eq!(*name, d.meta.name, "{}", call.name);
            // a unit with no text (a source unit) has a record of a target only to state the plan that library
            // lowers it to; the others have a record of each target, in the plan's order
            let silent = d.texts.is_empty() && h.texts.is_empty();
            let wanted: &[&str] = if silent { &[] } else { &order };
            if silent {
                assert!(
                    unit.meta.targets.iter().all(|r| {
                        let bare = TargetRecord {
                            key: r.key.clone(),
                            ..TargetRecord::default()
                        };
                        r.plan.is_some() || *r == bare
                    }),
                    "{}: {name}: a record of a unit with no text states a plan or only its target",
                    call.name
                );
            } else {
                assert_eq!(ids(&unit.meta.targets), wanted, "{}: {name}", call.name);
            }
            // each library's own record survives the join as it was stated, with its plan when the library lowers the unit
            // differently from the unit's own meta
            for (key, own) in [("cuda", &d.meta), ("host", &h.meta)] {
                let mut joined = unit.meta.record(key).cloned();
                let plan = joined.as_mut().and_then(|record| record.plan.take());
                if silent {
                    // only the plan is stated
                    if let Some(record) = joined {
                        assert_eq!(
                            record,
                            TargetRecord {
                                key: key.into(),
                                ..TargetRecord::default()
                            }
                        );
                    }
                } else {
                    assert_eq!(joined.as_ref(), own.record(key), "{}: {name}", call.name);
                }
                if let Some(plan) = plan {
                    let built = own.plan();
                    assert_eq!(plan, built, "{}: {name}: the plan of {key}", call.name);
                }
            }
            let keys: Vec<&str> = unit.texts.iter().map(|t| t.key.as_str()).collect();
            assert_eq!(keys, wanted, "{}: {name}", call.name);
        }
    }
}

#[test]
fn the_records_and_texts_of_a_unit_are_in_the_order_of_the_ids_whatever_the_order_of_the_plan() {
    let call = typed::calls().into_iter().next().unwrap();
    let (device, host) = both(&call);
    let (d_text, h_text) = (device.to_json(), host.to_json());
    for order in [["cuda", "host"], ["host", "cuda"]] {
        let merged =
            aerie_lowering::lower::merge(&merge_input::input(&order, &[&d_text, &h_text])).unwrap();
        let merged = KernelAnswer::from_json(&merged).unwrap();
        let unit = &merged.units[0];
        let records: Vec<&str> = unit.meta.targets.iter().map(|r| r.key.as_str()).collect();
        let texts: Vec<&str> = unit.texts.iter().map(|t| t.key.as_str()).collect();
        assert_eq!(records, ["cuda", "host"]);
        assert_eq!(texts, ["cuda", "host"]);
    }
}

#[test]
fn a_merge_of_answers_that_cannot_be_one_is_refused_by_name() {
    let call = typed::calls().into_iter().next().unwrap();
    let (device, host) = both(&call);
    let refused = |answers: String| aerie_lowering::lower::merge(&answers).unwrap_err().reason;
    let order = ["cuda", "host"];
    let (d_text, h_text) = (device.to_json(), host.to_json());
    let over = |answers: &[&str]| refused(merge_input::input(&order, answers));
    assert!(over(&[]).contains("a merge of no answers"));
    assert!(over(&["null"]).len() > 3);
    assert!(over(&["{}"]).len() > 3);
    assert!(refused("null".into()).len() > 3);
    assert!(refused("[]".into()).contains("no member \"plan\""));
    assert!(refused("{\"plan\":null,\"answers\":[]}".into()).contains("plan"));
    let no_answers = refused(format!("{{\"plan\":{}}}", merge_input::plan_of(&order)));
    assert!(no_answers.contains("no member \"answers\""), "{no_answers}");
    let stray = refused(merge_input::input(&["host"], &[&d_text, &h_text]));
    assert!(
        stray.contains("\"cuda\"") && stray.contains("no step"),
        "{stray}"
    );
    let unanswered = over(&[&d_text]);
    assert!(
        unanswered.contains("\"host\"") && unanswered.contains("no answer"),
        "{unanswered}"
    );
    let twice = over(&[&d_text, &d_text]);
    assert!(
        twice.contains("two answers are for the target \"cuda\""),
        "{twice}"
    );
    // an answer with no unit names no target
    let mut empty = host.clone();
    empty.units.clear();
    let nameless = over(&[&d_text, &empty.to_json()]);
    assert!(nameless.contains("target \"\""), "{nameless}");
    // a unit one answer lists that is no stage of a unit both list does not join
    let many = typed::calls()
        .into_iter()
        .map(|call| both(&call))
        .find(|(_, host)| host.units.len() > 1)
        .expect("a call with several units");
    let mut short = many.1.clone();
    short.units.last_mut().unwrap().meta.name = "stranger".into();
    let uneven = over(&[&many.0.to_json(), &short.to_json()]);
    assert!(uneven.contains("stranger"), "{uneven}");
    // a unit whose records name one target twice is refused whatever the order of the answers
    let mut relabelled = host.clone();
    for unit in &mut relabelled.units {
        for record in &mut unit.meta.targets {
            record.key = "cuda".into();
        }
    }
    let clash = over(&[&d_text, &relabelled.to_json()]);
    assert!(clash.contains("a record of the target"), "{clash}");
    // one answer alone is its own merge, with the record of its target
    let alone = aerie_lowering::lower::merge(&merge_input::input(&["host"], &[&h_text])).unwrap();
    let alone = KernelAnswer::from_json(&alone).unwrap();
    assert_eq!(alone.units[0].meta.targets, host.units[0].meta.targets);
}

/// The digests of the unit texts the fixture's calls lowered to before the records were keyed by target id, one line per text:
/// the call, the unit's place in the answer, the text's place in the unit, and the SHA-256 of the text.
const TEXT_DIGESTS: &str = "unit_text_digests.txt";

#[test]
fn the_texts_of_every_call_of_the_fixture_are_the_ones_the_earlier_records_wrote() {
    let mut found = vec![];
    for call in typed::calls() {
        let answer = typed::lowered(&call, false);
        for (unit, held) in answer.units.iter().enumerate() {
            for (text, one) in held.texts.iter().enumerate() {
                found.push((format!("{}.{unit}.{text}", call.name), one.text.clone()));
            }
        }
    }
    pins::pinned(TEXT_DIGESTS, &pins::lines(found));
}
