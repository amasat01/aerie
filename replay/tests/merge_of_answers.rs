//! The request's target members, read over a kernel of the fixture (`tests/data/typed_calls.jsonl`).
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod typed;
use aerie_lowering::lower::request::KernelRequest;
use aether_writers::contract::types::Target;
use aether_writers::contract::{Contract, Json};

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
