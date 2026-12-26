//! The entries a library file registers when several targets load it, over every kernel of the fixture
//! (`tests/data/typed_calls.jsonl`), in both orders of the build: for every unit and every target the unit lists, the digest the
//! description states for that target is the digest of an entry of the file, and that entry holds what the target's library
//! registers when it is built alone (its stages, team, slots, launch and the rest of its meta), so a door that finds its entry by
//! that digest reads its own library's unit and no other target's.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod merge_input;
mod typed;
use aerie_lowering::lower::request::{KernelAnswer, WideForm};
use aerie_lowering::lower::set_text;
use aerie_lowering::lower::unit_meta::Wire;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};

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

/// One registration read back from a set text: the unit's name and digest and the names of everything it declares, without the
/// unit's number and without the records of targets (their number is the number of targets that share the entry).
struct Entry {
    name: String,
    digest: Vec<u8>,
    members: Vec<String>,
}

/// The text between `start` and the next `end` after it.
fn between<'a>(text: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let from = text.find(start)? + start.len();
    Some(&text[from..from + text[from..].find(end)?])
}

/// The name a declaration line declares.
fn declared(line: &str) -> Option<&str> {
    line.split(" = ")
        .next()?
        .split_whitespace()
        .last()?
        .split('[')
        .next()
}

/// A declaration with its unit's number, the table place of its primal and the number of target records taken out, so the line of
/// an entry of a file and the line of the same unit in the library built alone are equal when the entry states the same thing.
fn normalised(line: &str, prefix: &str) -> String {
    let mut line = line.replace(prefix, "u_");
    for member in ["M(of_unit, ", "M(n_targets, "] {
        if let Some(at) = line.find(member) {
            let from = at + member.len();
            let end = from + line[from..].find(')').unwrap();
            line.replace_range(from..end, "#");
        }
    }
    line
}

/// The entries of a set text, in the order of the library's table.
fn entries(text: &str) -> Vec<Entry> {
    let mut found = vec![];
    for line in text.lines() {
        let Some(number) = between(line, "static const struct eg_unit_meta u", "_meta = ") else {
            continue;
        };
        let name = between(line, "M(name, \"", "\")").unwrap().to_string();
        let bytes = between(line, "M(digest, {", "})").unwrap();
        let digest = bytes
            .split(", ")
            .map(|b| u8::from_str_radix(b.trim_start_matches("0x"), 16).unwrap())
            .collect();
        let prefix = format!("u{number}_");
        let mut members: Vec<String> = text
            .lines()
            .filter(|l| l.starts_with("static const "))
            .filter(|l| {
                let rest = declared(l).and_then(|word| word.strip_prefix(&prefix));
                rest.is_some_and(|rest| {
                    let record = rest.starts_with('t')
                        && rest[1..].starts_with(|c: char| c.is_ascii_digit());
                    !record && rest != "targets"
                })
            })
            .map(|l| normalised(l, &prefix))
            .collect();
        members.sort();
        found.push(Entry {
            name,
            digest,
            members,
        });
    }
    found
}

fn digest_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
        .collect()
}

#[test]
fn every_target_of_a_file_finds_by_its_own_digest_the_unit_its_library_registers_alone() {
    let calls = typed::calls();
    assert!(calls.len() >= 25, "the fixture shrank to {}", calls.len());
    let (mut asked, mut shared, mut teamed, mut split) = (0, 0, 0, 0);
    for call in &calls {
        let device = typed::run(call, &typed::request_for(call, Target::Device, false)).unwrap();
        let host = typed::run(call, &typed::request_for(call, Target::Host, false)).unwrap();
        let beside = typed::request_for(call, Target::Host, false);
        let follower = typed::run(call, &beside).unwrap();
        for order in [["cuda", "host"], ["host", "cuda"]] {
            let texts = match order[0] {
                "cuda" => [device.to_json(), follower.to_json()],
                _ => [follower.to_json(), device.to_json()],
            };
            let merged =
                aerie_lowering::lower::merge(&merge_input::input(&order, &[&texts[0], &texts[1]]))
                    .unwrap();
            let merged = KernelAnswer::from_json(&merged).unwrap();
            let file = entries(&set_text(&input(&merged)).unwrap());
            for unit in &merged.units {
                for record in &unit.meta.targets {
                    let alone = match record.key.as_str() {
                        "cuda" => &device,
                        _ => &host,
                    };
                    let view = unit.meta.for_target(&record.key);
                    let at = |entries: &[Entry]| {
                        entries
                            .iter()
                            .filter(|e| {
                                e.name == view.name && e.digest == digest_bytes(&view.digest)
                            })
                            .count()
                    };
                    let who = format!("{} {order:?} {} {}", call.name, view.name, record.key);
                    assert_eq!(
                        at(&file),
                        1,
                        "{who}: one entry under the digest the target asks with"
                    );
                    let alone = entries(&set_text(&input(alone)).unwrap());
                    assert_eq!(at(&alone), 1, "{who}: the library alone states that digest");
                    let held = |entries: &[Entry]| {
                        let entry = entries
                            .iter()
                            .find(|e| e.name == view.name && e.digest == digest_bytes(&view.digest))
                            .unwrap();
                        entry.members.clone()
                    };
                    let (in_file, built) = (held(&file), held(&alone));
                    let differing: Vec<&String> =
                        in_file.iter().filter(|l| !built.contains(l)).collect();
                    let missing: Vec<&String> =
                        built.iter().filter(|l| !in_file.contains(l)).collect();
                    assert!(
                        differing.len() + missing.len() == 0,
                        "{who}: the entry is not the unit of that library alone: in the file {differing:?}, alone {missing:?}"
                    );
                    teamed += held(&file)
                        .iter()
                        .filter(|line| declared(line).is_some_and(|name| name.ends_with("_team")))
                        .count();
                    asked += 1;
                    let two = unit.meta.targets.len() > 1;
                    let same =
                        unit.meta.for_target("cuda").digest == unit.meta.for_target("host").digest;
                    shared += usize::from(two && same);
                    split += usize::from(two && !same);
                }
            }
        }
    }
    assert!(asked > 200, "{asked} asks");
    assert!(teamed > 0, "no entry holds the team of a stage");
    assert!(split > 0, "no unit has two entries");
    assert!(shared > 0, "no unit shares one entry between the targets");
}

/// The device answer and the host answer to a call, both asked with the thread form and `launch_bounds` of 128 threads; the host
/// writes no exports block into its text, as a text that is compiled alone does not ask for one, the device keeps its own.
fn bounded(call: &typed::Call) -> [KernelAnswer; 2] {
    let ask = |target: Target, exports_block: bool| {
        let mut request = typed::request_for(call, target, exports_block);
        request.settings.wide_form = WideForm::Thread;
        request.settings.launch_bounds = Some((128, 2));
        request
    };
    let device = typed::run_on(call, &ask(Target::Device, true), Some("sm_75")).unwrap();
    // the host card declares no launch bounds: the library resets them
    let host = typed::run(call, &ask(Target::Host, false)).unwrap();
    [device, host]
}

/// The merge of the two answers over a plan of `order`, the answers in that order.
fn merged_in(order: [&str; 2], device: &KernelAnswer, host: &KernelAnswer) -> KernelAnswer {
    let texts = match order[0] {
        "cuda" => [device.to_json(), host.to_json()],
        _ => [host.to_json(), device.to_json()],
    };
    let merged =
        aerie_lowering::lower::merge(&merge_input::input(&order, &[&texts[0], &texts[1]])).unwrap();
    KernelAnswer::from_json(&merged).unwrap()
}

/// The digest the description of `unit` states for the target `key`: the target's plan's, else the top level's.
fn described_digest(
    unit: &aerie_lowering::lower::request::UnitAnswer,
    key: &str,
) -> Option<String> {
    let described = Contract::parse(unit.description.as_ref()?).unwrap().0;
    let own = described.get("targets")?.get(key)?;
    let plan = own.get("plan").and_then(|plan| plan.get("digest"));
    let held = plan.or_else(|| described.get("digest"))?;
    held.str().map(String::from)
}

/// Every (name, digest) of a linked table once.
fn once_each(text: &str) -> Vec<String> {
    let mut seen: Vec<(String, Vec<u8>)> = vec![];
    let mut twice = vec![];
    for entry in entries(text) {
        let pair = (entry.name.clone(), entry.digest.clone());
        if seen.contains(&pair) {
            twice.push(entry.name);
        }
        seen.push(pair);
    }
    twice
}

/// A build of a host and a device with `launch_bounds` links in both orders: the device's block is the device's and the host's is
/// the host's own, two entries of the unit under two digests, each target's plan and description naming its own.
#[test]
fn a_host_and_a_device_with_launch_bounds_link_with_each_targets_own_digest_and_block() {
    let (mut wrong, mut apart) = (vec![], 0);
    for call in typed::calls().into_iter().chain(typed::finishing_calls()) {
        let [device, host] = bounded(&call);
        for order in [["cuda", "host"], ["host", "cuda"]] {
            let merged = merged_in(order, &device, &host);
            let who = format!("{} {order:?}", call.name);
            let text = match set_text(&input(&merged)) {
                Ok(text) => text,
                Err(why) => {
                    wrong.push(format!("{who}: {}", why.reason));
                    continue;
                }
            };
            wrong.extend(
                once_each(&text)
                    .into_iter()
                    .map(|n| format!("{who}: {n} twice")),
            );
            for unit in &merged.units {
                let (d, h) = (unit.meta.for_target("cuda"), unit.meta.for_target("host"));
                if d.launch.block == h.launch.block {
                    continue;
                }
                apart += 1;
                if d.digest == h.digest {
                    wrong.push(format!(
                        "{who}: {} states one digest for two blocks",
                        d.name
                    ));
                }
                for (key, own) in [("cuda", &d), ("host", &h)] {
                    if let Some(stated) = described_digest(unit, key) {
                        if stated != own.digest {
                            wrong.push(format!("{who}: {} {key} describes another digest", d.name));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    assert!(
        apart > 0,
        "a unit has a block on the device and none on the host"
    );
}

/// Each text key taken by one target of a build only (the other asked without it) links with every (name, digest) once.
#[test]
fn every_text_key_taken_by_one_target_links_with_every_name_and_digest_once() {
    use aether_contract::types::FoldForm;
    type Taker = fn(&mut aerie_lowering::lower::request::Settings);
    let keys: [(&str, Taker); 8] = [
        ("fold_form", |s| s.fold_form = FoldForm::Rolled),
        ("exports", |s| s.exports = Some([4096; 5])),
        ("literal_table", |s| s.literal_table = true),
        ("team_threads", |s| s.team_threads = 64),
        ("launch_bounds", |s| s.launch_bounds = Some((128, 2))),
        ("fold_rows", |s| s.fold_rows = Some(4)),
        ("warps", |s| s.warps = 8),
        ("fast_entries", |s| s.fast_entries = true),
    ];
    let mut wrong = vec![];
    for (key, take) in keys {
        for call in typed::calls().into_iter().chain(typed::finishing_calls()) {
            for taker in [Target::Device, Target::Host] {
                let ask = |target: Target| {
                    let mut request = typed::request_for(&call, target, true);
                    request.settings.wide_form = WideForm::Thread;
                    if target == taker {
                        take(&mut request.settings);
                    }
                    request
                };
                let (Ok(device), Ok(host)) = (
                    typed::run_on(&call, &ask(Target::Device), Some("sm_75")),
                    typed::run(&call, &ask(Target::Host)),
                ) else {
                    continue;
                };
                let merged = merged_in(["cuda", "host"], &device, &host);
                let who = format!("{key} by {taker:?} for {}", call.name);
                match set_text(&input(&merged)) {
                    Err(why) => wrong.push(format!("{who}: {}", why.reason)),
                    Ok(text) => wrong.extend(
                        once_each(&text)
                            .into_iter()
                            .map(|n| format!("{who}: {n} twice")),
                    ),
                }
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// The stage and dispatch references of a target's unit name the digest of the referenced unit's entry for that same target.
#[test]
fn the_references_of_a_target_name_the_digest_of_its_own_entry() {
    let (mut wrong, mut checked) = (vec![], 0);
    for call in typed::calls().into_iter().chain(typed::finishing_calls()) {
        let [device, host] = bounded(&call);
        let merged = merged_in(["cuda", "host"], &device, &host);
        for unit in &merged.units {
            for key in ["cuda", "host"] {
                let meta = unit.meta.for_target(key);
                let dispatched = meta.body.dispatches.iter().flat_map(|group| {
                    group
                        .classify
                        .iter()
                        .chain(&group.branches)
                        .chain(group.sweep.iter())
                });
                let named = meta
                    .stages
                    .iter()
                    .map(|stage| &stage.unit)
                    .chain(dispatched);
                for reference in named {
                    let Some(target) = merged.units.iter().find(|u| u.meta.name == reference.name)
                    else {
                        continue;
                    };
                    checked += 1;
                    let own = target.meta.for_target(key).digest;
                    if reference.digest != own {
                        wrong.push(format!(
                            "{} {key} names {} by another digest",
                            call.name, reference.name
                        ));
                    }
                }
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    assert!(
        checked > 0,
        "a unit of the corpus has a stage or a dispatch reference"
    );
}

/// Two targets whose entries differ in a member the digest covers, under one digest, are still refused at link.
#[test]
fn two_targets_that_differ_in_what_the_digest_covers_under_one_digest_are_refused_at_link() {
    let call = typed::calls().into_iter().next().unwrap();
    let device = typed::request_for(&call, Target::Device, true);
    let device = typed::run_on(&call, &device, Some("sm_75")).unwrap();
    let host = typed::request_for(&call, Target::Host, true);
    let host = typed::run(&call, &host).unwrap();
    let texts = [device.to_json(), host.to_json()];
    let merged = aerie_lowering::lower::merge(&merge_input::input(
        &["cuda", "host"],
        &[&texts[0], &texts[1]],
    ))
    .unwrap();
    let mut merged = KernelAnswer::from_json(&merged).unwrap();
    set_text(&input(&merged)).expect("the build links as it is");
    let unit = &mut merged.units[0];
    let mut plan = unit.meta.plan();
    plan.launch.group += 7;
    let record = unit
        .meta
        .targets
        .iter_mut()
        .find(|record| record.key == "host")
        .unwrap();
    record.plan = Some(plan);
    let why = set_text(&input(&merged)).unwrap_err().reason;
    assert!(why.contains("states one digest for both"), "{why}");
}
