//! The request's target members, read over a kernel of the fixture (`tests/data/typed_calls.jsonl`).
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod typed;
use aerie_lowering::lower::request::KernelRequest;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};

/// The request of a call for the host, with the member `key` replaced by `value`.
fn with_member(call: &typed::Call, key: &str, value: Json) -> String {
    let good = typed::request_for(call, Target::Host, false);
    let Json::Obj(mut members) = Contract::parse(&good.to_json()).unwrap().0 else {
        panic!("a request is an object");
    };
    members.retain(|(name, _)| name != key);
    members.push((key.into(), value));
    Json::Obj(members).to_text()
}

#[test]
fn a_companion_named_twice_and_the_retired_targets_and_facts_members_are_refused_by_name() {
    let call = typed::calls().into_iter().next().unwrap();
    let twice = Json::Arr(vec![Json::Str("cuda".into()), Json::Str("cuda".into())]);
    let why = KernelRequest::from_json(&with_member(&call, "companions", twice)).unwrap_err();
    assert!(
        why.reason.contains("request key companions") && why.reason.contains("named twice"),
        "{}",
        why.reason
    );
    let targets = Json::Arr(vec![Json::Str("Host".into())]);
    let facts = Json::Obj(vec![("Host".into(), Json::Str("{}".into()))]);
    for (key, value) in [("targets", targets), ("facts", facts)] {
        let why = KernelRequest::from_json(&with_member(&call, key, value)).unwrap_err();
        assert!(
            why.reason.contains(&format!("request key {key}")),
            "{key}: {}",
            why.reason
        );
    }
}
