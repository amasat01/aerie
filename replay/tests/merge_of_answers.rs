//! The merge of the two libraries' answers of one build, over every kernel of the fixture (`tests/data/typed_calls.jsonl`): the
//! device library leads and states the record the host lowers to, the host library lowers beside it, and the door joins the two
//! answers into the one a single library serving both targets would give. The reference is that property itself: every kernel
//! lowers for both targets, and the join does not depend on the order the answers are handed over in.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod typed;
use aerie_lowering::lower::request::{KernelAnswer, KernelRequest};
use aether_writers::contract::types::Target;
use aether_writers::contract::{Contract, Json};

/// The answers of the two libraries to the call, device first.
fn both(call: &typed::Call) -> (KernelAnswer, KernelAnswer) {
    let mut lead = typed::request_for(call, Target::Device, &[], false);
    lead.companions = vec![Target::Host];
    let device =
        typed::run(call, &lead).unwrap_or_else(|why| panic!("{}: device: {why}", call.name));
    let mut beside = typed::request_for(call, Target::Host, &[], false);
    beside.peer = Some((Target::Device, device.peer.clone().expect("a record")));
    let host = typed::run(call, &beside).unwrap_or_else(|why| panic!("{}: host: {why}", call.name));
    (device, host)
}

#[test]
fn every_kernel_of_the_fixture_merges_to_one_answer_whatever_the_order_of_the_answers() {
    let calls = typed::calls();
    assert!(
        calls.len() >= 25,
        "the fixture shrank to {} calls",
        calls.len()
    );
    for call in &calls {
        let (device, host) = both(call);
        let device_first = format!("[{},{}]", device.to_json(), host.to_json());
        let host_first = format!("[{},{}]", host.to_json(), device.to_json());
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
        let alone = typed::lowered(call, &[], false);
        assert_eq!(merged.units.len(), alone.units.len(), "{}", call.name);
        for (unit, (d, h)) in merged
            .units
            .iter()
            .zip(device.units.iter().zip(&host.units))
        {
            assert_eq!(unit.meta.name, h.meta.name, "{}", call.name);
            assert_eq!(unit.meta.name, d.meta.name, "{}", call.name);
            let targets: Vec<Target> = unit.texts.iter().map(|text| text.target).collect();
            let wanted: Vec<Target> = h.texts.iter().chain(&d.texts).map(|t| t.target).collect();
            assert_eq!(targets, wanted, "{}: {}", call.name, unit.meta.name);
        }
    }
}

/// The request of a call for the host, with the member `key` replaced by `value`.
fn with_member(call: &typed::Call, key: &str, value: Json) -> String {
    let good = typed::request_for(call, Target::Host, &[], false);
    let Json::Obj(mut members) = Contract::parse(&good.to_json()).unwrap().0 else {
        panic!("a request is an object");
    };
    members.retain(|(name, _)| name != key);
    members.push((key.into(), value));
    Json::Obj(members).to_text()
}

#[test]
fn a_target_named_twice_is_refused_by_name_in_targets_companions_and_facts() {
    let call = typed::calls().into_iter().next().unwrap();
    let twice = || Json::Arr(vec![Json::Str("Host".into()), Json::Str("Host".into())]);
    for key in ["targets", "companions"] {
        let why = KernelRequest::from_json(&with_member(&call, key, twice())).unwrap_err();
        assert!(
            why.reason.contains(&format!("request key {key}"))
                && why.reason.contains("named twice"),
            "{key}: {}",
            why.reason
        );
    }
    let answer = Json::Str("{}".into());
    let facts = Json::Obj(vec![
        ("Host".into(), answer.clone()),
        ("Host".into(), answer),
    ]);
    let why = KernelRequest::from_json(&with_member(&call, "facts", facts)).unwrap_err();
    assert!(why.reason.contains("request key facts"), "{}", why.reason);
}
