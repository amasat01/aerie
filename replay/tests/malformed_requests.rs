//! A malformed request is refused by name and never panics. Two kinds of test share the fixture's requests. The rows change one
//! member of the request of a kernel with a derived reverse (its sinks, targets and names) and assert a refusal that names the
//! member, never an answer. The sweep changes every fixture request one member at a time over the request's own classes
//! (node handles: out of range, negative, past 32 bits; targets, names and their lists: emptied, one twice, left out) and asserts
//! that no outcome is a panic. The facts answers are the library's, not the request's, and are not mutated.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]
#![allow(
    dead_code,
    reason = "the helper modules are shared by the test files, and each file uses a part of them"
)]

mod common;
mod typed;
use aerie_lowering::lower::request::KernelRequest;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};
use std::sync::Mutex;

/// Where each panic of the sweep happened, as `file:line` and the message.
static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The members that carry a node handle, a target or a name: the classes the mutations are made in.
const CLASSES: [&str; 7] = [
    "sinks",
    "target",
    "planes",
    "shared",
    "reserved_names",
    "declared",
    "exempt",
];

/// The numbers a handle is replaced with: past every node of a context, negative, and past 32 bits.
const WILD: [&str; 3] = ["99999", "-1", "4294967296"];

/// The path of one member of a JSON tree: object keys and list positions from the root.
#[derive(Clone, Debug)]
enum Step {
    Key(String),
    At(usize),
}

/// Every path of the tree whose value `keep` accepts, with the value.
fn paths(json: &Json, here: &mut Vec<Step>, out: &mut Vec<(Vec<Step>, Json)>) {
    out.push((here.clone(), json.clone()));
    match json {
        Json::Obj(members) => {
            for (key, value) in members {
                here.push(Step::Key(key.clone()));
                paths(value, here, out);
                here.pop();
            }
        }
        Json::Arr(items) => {
            for (at, value) in items.iter().enumerate() {
                here.push(Step::At(at));
                paths(value, here, out);
                here.pop();
            }
        }
        _ => {}
    }
}

/// The member of `json` at `path`.
fn at<'a>(json: &'a mut Json, path: &[Step]) -> &'a mut Json {
    match (path.first(), json) {
        (None, json) => json,
        (Some(Step::Key(key)), Json::Obj(members)) => {
            let (_, value) = members.iter_mut().find(|(k, _)| k == key).unwrap();
            at(value, &path[1..])
        }
        (Some(Step::At(at_)), Json::Arr(items)) => at(&mut items[*at_], &path[1..]),
        _ => unreachable!("a path of this tree"),
    }
}

/// The mutated copies of `request`: one member changed in each.
fn mutants(request: &Json) -> Vec<(String, Json)> {
    let mut all = Vec::new();
    paths(request, &mut Vec::new(), &mut all);
    let mut out = Vec::new();
    for (path, value) in all {
        let in_class = |key: &str| {
            path.iter()
                .any(|step| matches!(step, Step::Key(k) if k == key))
        };
        let label = format!("{path:?}");
        let mut change = |what: &str, to: Json| {
            let mut copy = request.clone();
            *at(&mut copy, &path) = to;
            out.push((format!("{label} {what}"), copy));
        };
        match &value {
            Json::Num(_) if in_class("sinks") && matches!(path.last(), Some(Step::At(0))) => {
                for n in WILD {
                    change(n, Json::Num(n.into()));
                }
            }
            Json::Arr(items) if matches!(path.last(), Some(Step::Key(k)) if CLASSES.contains(&k.as_str())) =>
            {
                change("emptied", Json::Arr(vec![]));
                if let Some(first) = items.first() {
                    let mut twice = items.clone();
                    twice.push(first.clone());
                    change("first member twice", Json::Arr(twice));
                }
            }
            _ => {}
        }
        // a member left out of its object
        if let Some((Step::Key(key), parent)) = path.split_last().map(|(k, p)| (k.clone(), p)) {
            if !CLASSES.contains(&key.as_str()) {
                continue;
            }
            let mut copy = request.clone();
            if let Json::Obj(members) = at(&mut copy, parent) {
                members.retain(|(k, _)| *k != key);
            }
            out.push((format!("{label} left out"), copy));
        }
    }
    out
}

/// Every fixture request, changed one member at a time, is refused or lowered and never panics.
#[test]
fn no_mutated_request_panics() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        let place = info
            .location()
            .map_or(String::new(), |l| format!("{}:{}", l.file(), l.line()));
        PANICS.lock().unwrap().push(format!("{place}: {info}"));
    }));
    let (mut tried, mut refused) = (0, 0);
    for call in typed::calls() {
        let target = if call.name.ends_with("device") {
            Target::Device
        } else {
            Target::Host
        };
        let good = typed::request_for(&call, target, false);
        assert!(
            typed::run(&call, &good).is_ok(),
            "{}: the unmutated request lowers",
            call.name
        );
        let whole = Contract::parse(&good.to_json()).unwrap().0;
        for (what, mutant) in mutants(&whole) {
            let text = mutant.to_text();
            tried += 1;
            let done = std::panic::catch_unwind(|| {
                let request = KernelRequest::from_json(&text).map_err(|why| why.reason)?;
                typed::run(&call, &request).map(|_| ())
            });
            match done {
                Ok(Err(_)) => refused += 1,
                Ok(Ok(())) => {}
                Err(_) => PANICS
                    .lock()
                    .unwrap()
                    .push(format!("  while lowering {}: {what}", call.name)),
            }
        }
    }
    std::panic::set_hook(previous);
    let panics = PANICS.lock().unwrap();
    println!(
        "{tried} mutants, {refused} refused, {} panics",
        panics.len()
    );
    assert!(panics.is_empty(), "panics:\n{}", panics.join("\n"));
}

/// The kernel of the fixture the rows change: a sum with a derived reverse, so a body, a derived member and planes are all stated.
const CALL: &str = "whole_sum_reversed_host";

/// The steps of a path written as object keys and list positions (the segments that are numbers).
fn steps(path: &[&str]) -> Vec<Step> {
    path.iter()
        .map(|part| {
            part.parse()
                .map_or_else(|_| Step::Key((*part).into()), Step::At)
        })
        .collect()
}

/// The line of the fixture the rows change.
fn fixture() -> typed::Call {
    typed::calls()
        .into_iter()
        .find(|call| call.name == CALL)
        .expect("a line of the fixture")
}

/// The refusal the host library gives to the request after `change` has set the member at `path`: the test fails when the request is
/// lowered instead, and a panic of the library fails it too.
fn refusal(path: &[&str], change: &Json) -> String {
    let path = steps(path);
    let outcome = typed::lowered_after(&fixture(), &|members| {
        let mut whole = Json::Obj(std::mem::take(members));
        *at(&mut whole, &path) = change.clone();
        let Json::Obj(changed) = whole else {
            unreachable!()
        };
        *members = changed;
    });
    match outcome {
        Ok(answer) => panic!(
            "{path:?}: a malformed request was lowered to {} units",
            answer.units.len()
        ),
        Err(reason) => reason,
    }
}

/// The request as it stands lowers: the rows below are refusals of the one member they change.
#[test]
fn the_unchanged_request_is_lowered() {
    assert!(typed::lowered_after(&fixture(), &|_| {}).is_ok());
}

/// A sink handle past the nodes of the dump names no node.
#[test]
fn a_body_sink_past_the_nodes_is_refused() {
    refusal(
        &["body", "Plain", "sinks"],
        &Json::Arr(vec![Json::Num("999999".into())]),
    );
}

/// A negative sink handle names no node.
#[test]
fn a_negative_body_sink_is_refused() {
    refusal(
        &["body", "Plain", "sinks"],
        &Json::Arr(vec![Json::Num("-1".into())]),
    );
}

/// A request for an empty target id is not a request for one build.
#[test]
fn a_request_for_no_target_is_refused() {
    let why = refusal(&["target"], &Json::Str(String::new()));
    assert!(why.contains("serves the target host"), "{why}");
}

/// A target id this library does not serve is refused by name.
#[test]
fn a_target_no_library_serves_is_refused() {
    let why = refusal(&["target"], &Json::Str("tpu".into()));
    assert!(why.contains("not tpu"), "{why}");
}

/// A derived member that bears the kernel's own name would make two units of one name.
#[test]
fn a_derived_member_named_as_its_kernel_is_refused() {
    refusal(
        &["derived", "0", "member", "name"],
        &Json::Str("whole_sum".into()),
    );
}

/// A sink handle of a derived kernel's body past the nodes of the dump names no node, and the refusal names the kernel and the node.
#[test]
fn a_derived_member_sink_past_the_nodes_is_refused() {
    let why = refusal(
        &["derived", "0", "member", "sinks"],
        &Json::Arr(vec![Json::Num("999999".into())]),
    );
    assert!(
        why.contains("node 999999") && why.contains("is not in the context"),
        "{why}"
    );
}

/// A target stated as a list is not a request for one build.
#[test]
fn a_target_stated_as_a_list_is_refused() {
    let why = refusal(&["target"], &Json::Arr(vec![Json::Str("host".into())]));
    assert!(why.contains("target"), "{why}");
}

/// A kernel without a name has none to state its units by.
#[test]
fn a_kernel_without_a_name_is_refused() {
    refusal(&["name"], &Json::Str(String::new()));
}

/// A plane stated twice is two slots of one name.
#[test]
fn a_plane_stated_twice_is_refused() {
    refusal(
        &["planes"],
        &Json::Arr(
            ["x", "x", "a"]
                .iter()
                .map(|n| Json::Str((*n).into()))
                .collect(),
        ),
    );
}

#[test]
fn a_request_states_its_sample_space_and_refuses_the_retired_member_by_name() {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "matrix_item_device")
        .expect("a kernel of the fixture");
    let text = typed::request_for(&call, Target::Device, false).to_json();
    assert!(text.contains("\"sample_space\""), "{text}");
    assert!(!text.contains("lane_space"), "{text}");
    let retired = text.replace("\"sample_space\"", "\"lane_space\"");
    let refusal = KernelRequest::from_json(&retired).expect_err("the retired member");
    assert!(refusal.reason.contains("lane_space"), "{}", refusal.reason);
}
