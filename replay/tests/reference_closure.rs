//! A linked table closes its references per target: every unit a target lists is the one entry of the table under the name and
//! digest the target's description states, and every reference of that entry (the stages of a split unit, the classify, branch and
//! sweep units of a dispatch group, the primal of a derived unit) is the entry the same target's description states for the unit it
//! names. Walked over the kernels of the fixture, unbounded and with `launch_bounds` on the device, for a host and a device in both
//! orders of the plan and for each of them built alone.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod merge_input;
mod typed;
use aerie_lowering::lower::request::{KernelAnswer, UnitAnswer, WideForm};
use aerie_lowering::lower::set_text;
use aerie_lowering::lower::unit_meta::Wire;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};

/// The device the answers are written for.
const ARCH: &str = "sm_75";

/// One entry of a linked table: its place, its name and digest, the units it names and the place of its primal.
struct Row {
    place: usize,
    name: String,
    digest: String,
    refs: Vec<(String, String, String)>,
    primal: Option<usize>,
}

/// The text between `start` and the next `end` after it.
fn between<'a>(text: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let from = text.find(start)? + start.len();
    Some(&text[from..from + text[from..].find(end)?])
}

/// The hex of the digest bytes a declaration line states.
fn digest_of(line: &str) -> String {
    between(line, "M(digest, {", "})")
        .unwrap()
        .split(", ")
        .map(|b| b.trim_start_matches("0x"))
        .map(|b| u8::from_str_radix(b, 16).unwrap())
        .fold(String::new(), |hex, b| hex + &format!("{b:02x}"))
}

/// The entries of a set text with every reference each one states.
fn rows(text: &str) -> Vec<Row> {
    let mut found = vec![];
    for line in text.lines() {
        let Some(number) = between(line, "static const struct eg_unit_meta u", "_meta = ") else {
            continue;
        };
        let place: usize = number.parse().unwrap();
        let prefix = format!("u{place}_");
        let mut refs = vec![];
        let mut primal = None;
        for held in text.lines().filter(|l| l.starts_with("static const ")) {
            let Some(word) =
                between(held, " eg_unit_ref ", " = ").and_then(|w| w.strip_prefix(&prefix))
            else {
                if let Some(at) = held.find("M(of_unit, ").filter(|_| held.contains(&prefix)) {
                    let rest = &held[at + 11..];
                    primal = rest[..rest.find(')').unwrap()].parse().ok();
                }
                continue;
            };
            let name = between(held, "M(name, \"", "\")").unwrap().to_string();
            refs.push((word.to_string(), name, digest_of(held)));
        }
        found.push(Row {
            place,
            name: between(line, "M(name, \"", "\")").unwrap().to_string(),
            digest: digest_of(line),
            refs,
            primal,
        });
    }
    found
}

/// The digest the description of `unit` states for the target `key`: the plan of the target's entry, else the unit's own.
fn digest_for(unit: &UnitAnswer, key: &str) -> Option<String> {
    let described = Contract::parse(unit.description.as_ref()?).unwrap().0;
    let plan = described
        .get("targets")
        .and_then(|t| t.get(key))
        .and_then(|own| own.get("plan"))
        .and_then(|plan| plan.get("digest"));
    plan.or_else(|| described.get("digest"))?
        .str()
        .map(String::from)
}

/// The input of the set text over the units of one answer.
fn input(answer: &KernelAnswer) -> String {
    let units = answer.units.iter().map(|u| u.meta.put());
    Json::Obj(vec![
        ("units".into(), Json::Arr(units.collect())),
        (
            "answers".into(),
            Json::Arr(vec![Json::Num(answer.units.len().to_string())]),
        ),
    ])
    .to_text()
}

/// The merge of the answers of `keys`, in that order.
fn merged_of(keys: &[&str], answers: &[&KernelAnswer]) -> KernelAnswer {
    let texts: Vec<String> = answers.iter().map(|a| a.to_json()).collect();
    let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
    let merged = aerie_lowering::lower::merge(&merge_input::input(keys, &texts)).unwrap();
    KernelAnswer::from_json(&merged).unwrap()
}

/// What is wrong in the table of `merged` for the target `key`, which lists the units of `own`.
fn closure(who: &str, merged: &KernelAnswer, key: &str, own: &KernelAnswer) -> Vec<String> {
    let text = match set_text(&input(merged)) {
        Ok(text) => text,
        Err(why) => return vec![format!("{who}: the table is refused: {}", why.reason)],
    };
    let table = rows(&text);
    let stated = |name: &str| {
        merged
            .units
            .iter()
            .find(|u| u.meta.name == name)
            .and_then(|u| digest_for(u, key))
    };
    let once = |name: &str, digest: &str| {
        table
            .iter()
            .filter(|r| r.name == name && r.digest == digest)
            .count()
    };
    let mut wrong = vec![];
    for unit in &own.units {
        let name = &unit.meta.name;
        let Some(digest) = stated(name) else { continue };
        if once(name, &digest) != 1 {
            wrong.push(format!(
                "{who}: {key} lists {name} under a digest the table holds {} times",
                once(name, &digest)
            ));
            continue;
        }
        let row = table
            .iter()
            .find(|r| r.name == *name && r.digest == digest)
            .unwrap();
        for (what, named, with) in &row.refs {
            match stated(named) {
                Some(own_digest) if own_digest == *with && once(named, with) == 1 => {}
                _ => wrong.push(format!("{who}: {key}'s {name} names {named} ({what}) by a digest that is not {key}'s entry of it")),
            }
        }
        if let Some(at) = row.primal {
            let primal = table.iter().find(|r| r.place == at).unwrap();
            if stated(&primal.name).as_deref() != Some(primal.digest.as_str()) {
                wrong.push(format!(
                    "{who}: {key}'s {name} has the primal {} of another target's entry",
                    primal.name
                ));
            }
        }
    }
    wrong
}

/// The answers of a call: `bounded` states `launch_bounds` (128, 2) with the thread form.
fn answers(call: &typed::Call, bounded: bool) -> [KernelAnswer; 2] {
    let ask = |target: Target, exports_block: bool| {
        let mut request = typed::request_for(call, target, exports_block);
        if bounded {
            request.settings.wide_form = WideForm::Thread;
            request.settings.launch_bounds = Some((128, 2));
        }
        request
    };
    let device = typed::run_on(call, &ask(Target::Device, true), Some(ARCH)).unwrap();
    let host = typed::run(call, &ask(Target::Host, false)).unwrap();
    [device, host]
}

#[test]
fn every_reference_of_a_linked_table_is_the_entry_of_the_target_that_lists_it() {
    let mut calls = typed::calls();
    calls.push(typed::eigh_values_32());
    calls.extend(typed::finishing_calls());
    let mut wrong = vec![];
    let mut walked = 0;
    for call in calls {
        for bounded in [false, true] {
            let [device, host] = answers(&call, bounded);
            // no host card declares `launch_bounds`: a host alone is asked without it
            let host_alone = if bounded {
                answers(&call, false)[1].clone()
            } else {
                host.clone()
            };
            let both = [("cuda", &device), ("host", &host)];
            let tag = |what: &str| {
                format!(
                    "{} {} {what}",
                    call.name,
                    if bounded { "bounded" } else { "unbounded" }
                )
            };
            for order in [[both[0], both[1]], [both[1], both[0]]] {
                let merged = merged_of(&[order[0].0, order[1].0], &[order[0].1, order[1].1]);
                for (key, own) in both {
                    walked += 1;
                    wrong.extend(closure(
                        &tag(&format!("{:?}", [order[0].0, order[1].0])),
                        &merged,
                        key,
                        own,
                    ));
                }
            }
            for (key, own) in [("cuda", &device), ("host", &host_alone)] {
                walked += 1;
                let alone = merged_of(&[key], &[own]);
                wrong.extend(closure(&tag(&format!("{key} alone")), &alone, key, own));
            }
        }
    }
    assert_ne!(walked, 0);
    assert_eq!(wrong, Vec::<String>::new());
}

/// In a build of a host and a device, in both orders of the plan, every unit's digest for a target is the digest that target's
/// library states built alone.
#[test]
fn every_unit_of_a_two_target_build_states_for_each_target_its_digest_built_alone() {
    let mut calls = typed::calls();
    calls.push(typed::eigh_values_32());
    calls.extend(typed::finishing_calls());
    let (mut wrong, mut checked) = (vec![], 0);
    for call in calls {
        for bounded in [false, true] {
            let [device, host] = answers(&call, bounded);
            for order in [["cuda", "host"], ["host", "cuda"]] {
                let merged = if order[0] == "cuda" {
                    merged_of(&order, &[&device, &host])
                } else {
                    merged_of(&order, &[&host, &device])
                };
                for (key, alone) in [("cuda", &device), ("host", &host)] {
                    for unit in &alone.units {
                        let name = &unit.meta.name;
                        let joined = merged.units.iter().find(|u| u.meta.name == *name).unwrap();
                        checked += 1;
                        let stated = (joined.meta.for_target(key).digest, digest_for(joined, key));
                        if stated != (unit.meta.digest.clone(), Some(unit.meta.digest.clone())) {
                            wrong.push(format!("{} {order:?}: {name} on {key}", call.name));
                        }
                    }
                }
            }
        }
    }
    assert_ne!(checked, 0);
    assert_eq!(wrong, Vec::<String>::new());
}
