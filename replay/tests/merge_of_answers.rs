//! The request's target members, read over a kernel of the fixture (`tests/data/typed_calls.jsonl`), and the merge of the answers
//! of the libraries of a build: what each target reads of a unit is what it reads of the unit built alone, whatever the order of
//! the answers and of the plan.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod merge_input;
mod typed;
use aerie_lowering::lower::request::{KernelAnswer, KernelRequest, Settings, WideForm};
use aerie_lowering::lower::unit_meta::Wire;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};

/// The device the eigen solve is split for: one whose warp rows the card lists.
const ARCH: &str = "sm_75";

/// The kernels the views are swept over: the typed calls, the values-only eigen solve of 32 rows and the finishing calls, each
/// lowered for a device of architecture `ARCH`.
fn corpus() -> Vec<typed::Call> {
    let mut calls = typed::calls();
    calls.push(typed::eigh_values_32());
    calls.extend(typed::finishing_calls());
    calls
}

/// The answer texts of the device library and of the host library to `call`, both asked with the settings `set` states.
fn answers_of(call: &typed::Call, set: &dyn Fn(&mut Settings)) -> Result<[String; 2], String> {
    let mut device = typed::request_for(call, Target::Device, true);
    set(&mut device.settings);
    let mut host = typed::request_for(call, Target::Host, true);
    set(&mut host.settings);
    Ok([
        typed::run_on(call, &device, Some(ARCH))?.to_json(),
        typed::run(call, &host)?.to_json(),
    ])
}

/// The merge of `answers` over a plan of the targets in `order`.
fn merged(order: &[&str], answers: &[&str]) -> Result<KernelAnswer, String> {
    aerie_lowering::lower::merge(&merge_input::input(order, answers))
        .map(|text| KernelAnswer::from_json(&text).unwrap())
        .map_err(|why| why.reason)
}

/// `value` with its objects' members sorted by name and without the members the build states over the whole unit (`loads`,
/// `dispatch_costs`), which no target's own description holds.
fn canon(value: &Json) -> Json {
    match value {
        Json::Obj(members) => {
            let mut kept: Vec<(String, Json)> = members
                .iter()
                .filter(|(name, _)| name != "loads" && name != "dispatch_costs")
                .map(|(name, member)| (name.clone(), canon(member)))
                .collect();
            kept.sort_by(|a, b| a.0.cmp(&b.0));
            Json::Obj(kept)
        }
        Json::Arr(items) => Json::Arr(items.iter().map(canon).collect()),
        other => other.clone(),
    }
}

/// What the target `key` reads of a description: its top level overlaid by the target's plan, a member the plan states `null` taken
/// away, the target's own entry set apart, and every stage description it lists read the same way.
fn viewed(description: &Json, key: &str) -> Json {
    let Json::Obj(members) = description else {
        return canon(description);
    };
    let entry = description.get("targets").and_then(|t| t.get(key));
    let mut view: Vec<(String, Json)> = members
        .iter()
        .filter(|(name, _)| name != "targets")
        .cloned()
        .collect();
    if let Some(Json::Obj(plan)) = entry.and_then(|e| e.get("plan")) {
        for (name, member) in plan {
            view.retain(|(held, _)| held != name);
            if *member != Json::Null {
                view.push((name.clone(), member.clone()));
            }
        }
    }
    // what the target's entry states of its own text; an entry that states nothing (a unit the target writes no text for) is no
    // entry
    if let Some(Json::Obj(own)) = entry {
        let stated = |(name, member): &&(String, Json)| {
            name != "plan" && *member != Json::Null && *member != Json::Obj(vec![])
        };
        let own: Vec<(String, Json)> = own.iter().filter(stated).cloned().collect();
        if !own.is_empty() {
            view.push(("@target".into(), Json::Obj(own)));
        }
    }
    for (_, member) in view.iter_mut().filter(|(name, _)| name == "stages") {
        let Json::Arr(stages) = member else { continue };
        for stage in stages {
            let Json::Obj(parts) = stage else { continue };
            for (_, stated) in parts.iter_mut().filter(|(name, _)| name == "description") {
                *stated = viewed(stated, key);
            }
        }
    }
    canon(&Json::Obj(view))
}

/// The description of a unit of an answer.
fn description_of(unit: &aerie_lowering::lower::request::UnitAnswer) -> Option<Json> {
    unit.description
        .as_ref()
        .map(|text| Contract::parse(text).unwrap().0)
}

/// The units the target `key` lists in `solo` (its answer built alone) whose view or meta in `both` is not the one in `solo`.
fn differences(both: &KernelAnswer, solo: &KernelAnswer, key: &str) -> (Vec<String>, Vec<String>) {
    let (mut views, mut metas) = (vec![], vec![]);
    for unit in &solo.units {
        let name = &unit.meta.name;
        let Some(joined) = both.units.iter().find(|held| held.meta.name == *name) else {
            views.push(format!("{key}: no unit {name}"));
            continue;
        };
        if let (Some(alone), Some(together)) = (description_of(unit), description_of(joined)) {
            if viewed(&together, key) != viewed(&alone, key) {
                views.push(format!("{key}: {name}"));
            }
        }
        let meta = |held: &aerie_lowering::lower::request::UnitAnswer| {
            let mut meta = held.meta.for_target(key);
            meta.targets.clear();
            meta.put().to_text()
        };
        if meta(joined) != meta(unit) {
            metas.push(format!("{key}: {name}"));
        }
    }
    (views, metas)
}

/// The units whose view and whose meta differ for a target between a build of both targets (the plan over `order`, the answers in
/// either order) and the target built alone, over every kernel of the corpus. `set` is stated for every step; the host declares no
/// key a device alone declares, so the host built alone is asked without it when `host_declares` is false.
fn sweep(
    order: &[&str],
    set: &dyn Fn(&mut Settings),
    host_set: &dyn Fn(&mut Settings),
) -> (Vec<String>, Vec<String>) {
    let (mut views, mut metas) = (vec![], vec![]);
    for call in corpus() {
        let [device, host] =
            answers_of(&call, set).unwrap_or_else(|why| panic!("{}: {why}", call.name));
        let host_alone = answers_of(&call, host_set).unwrap()[1].clone();
        let solo = [
            ("cuda", merged(&["cuda"], &[&device]).unwrap()),
            ("host", merged(&["host"], &[&host_alone]).unwrap()),
        ];
        for pair in [[&device, &host], [&host, &device]] {
            let both = merged(order, &[pair[0], pair[1]])
                .unwrap_or_else(|why| panic!("{}: {why}", call.name));
            for (key, alone) in &solo {
                let (v, m) = differences(&both, alone, key);
                views.extend(v.into_iter().map(|d| format!("{} {d}", call.name)));
                metas.extend(m.into_iter().map(|d| format!("{} {d}", call.name)));
            }
        }
    }
    (views, metas)
}

/// The view of every target of a unit is the view of the target built alone, key for key, whatever the order of the answers (a
/// member the target's plan states `null` is the target's absence).
#[test]
fn the_view_of_every_target_is_that_target_built_alone_in_both_orders() {
    assert_eq!(corpus().len(), 32);
    let (views, _) = sweep(&["cuda", "host"], &|_| {}, &|_| {});
    assert_eq!(views, Vec::<String>::new());
}

/// The same holds when the plan lists the host before a device whose id sorts after it.
#[test]
fn a_device_whose_id_sorts_after_host_merges_to_the_same_views() {
    let (views, metas) = sweep(&["host", "cuda"], &|_| {}, &|_| {});
    assert_eq!(views, Vec::<String>::new());
    assert_eq!(metas, Vec::<String>::new());
}

/// A text key one card declares (`launch_bounds`) is taken by that target alone: the meta every target reads is the meta of the
/// target built alone, in both orders.
#[test]
fn the_meta_of_every_target_is_its_meta_built_alone_in_both_orders() {
    let thread = |settings: &mut Settings| settings.wide_form = WideForm::Thread;
    let set = |settings: &mut Settings| {
        thread(settings);
        settings.launch_bounds = Some((128, 2));
    };
    let (_, metas) = sweep(&["cuda", "host"], &set, &thread);
    assert_eq!(metas, Vec::<String>::new());
    let (_, metas) = sweep(&["host", "cuda"], &set, &thread);
    assert_eq!(metas, Vec::<String>::new());
}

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
fn the_retired_members_of_a_request_are_refused_by_name() {
    let call = typed::calls().into_iter().next().unwrap();
    let targets = Json::Arr(vec![Json::Str("Host".into())]);
    let facts = Json::Obj(vec![("Host".into(), Json::Str("{}".into()))]);
    let others = Json::Arr(vec![Json::Str("cuda".into())]);
    let records = Json::Obj(vec![("cuda".into(), Json::Str("{}".into()))]);
    for (key, value) in [
        ("targets", targets),
        ("facts", facts),
        ("companions", others),
        ("writers", records),
    ] {
        let why = KernelRequest::from_json(&with_member(&call, key, value)).unwrap_err();
        assert!(
            why.reason.contains(&format!("request key {key}")),
            "{key}: {}",
            why.reason
        );
    }
}

/// The answer text with the member `settings_left` stated as the libraries of a build state it.
fn stating_left(answer: &str, undeclared: &[&str], surface: &[&str]) -> String {
    let names = |list: &[&str]| Json::Arr(list.iter().map(|k| Json::Str((*k).into())).collect());
    let Json::Obj(mut members) = Contract::parse(answer).unwrap().0 else {
        panic!("an answer is an object");
    };
    members.retain(|(name, _)| name != "settings_left");
    members.push((
        "settings_left".into(),
        Json::Obj(vec![
            ("undeclared".into(), names(undeclared)),
            ("surface".into(), names(surface)),
        ]),
    ));
    Json::Obj(members).to_text()
}

/// A surface key one target does not declare is refused naming the key and that target; a key no target declares is refused naming
/// the targets; a text key one target declares is taken there and left by the other.
#[test]
fn a_surface_key_one_target_does_not_declare_is_refused_naming_the_key_and_target() {
    let call = typed::calls().into_iter().next().unwrap();
    let [device, host] = answers_of(&call, &|_| {}).unwrap();
    for key in [
        "wide_form",
        "linalg_form",
        "route_to_ordered",
        "auto_segmented_set",
    ] {
        let took = stating_left(&device, &[], &[key]);
        let left = stating_left(&host, &[key], &[]);
        let why = merged(&["cuda", "host"], &[&took, &left]).unwrap_err();
        let sentence = format!(
            "build settings key \"{key}\" changes what a caller binds and the targets [\"host\"] do not declare it: state it only in a build whose every target declares it"
        );
        assert!(why.contains(&sentence), "{key}: {why}");
    }
    let (first, second) = (
        stating_left(&device, &["warps"], &[]),
        stating_left(&host, &["warps"], &[]),
    );
    let why = merged(&["cuda", "host"], &[&first, &second]).unwrap_err();
    assert!(
        why.contains(
            "build settings key \"warps\" is declared by none of the targets [\"cuda\", \"host\"]"
        ),
        "{why}"
    );
    let text = stating_left(&host, &["launch_bounds"], &[]);
    let both = merged(&["cuda", "host"], &[&device, &text]).unwrap();
    assert_ne!(both.units.len(), 0);
}

/// The merged answer states no source of the meta: each linked file's meta is written over its own entries.
#[test]
fn the_merged_answer_states_no_meta_source() {
    let call = typed::calls().into_iter().next().unwrap();
    let [device, host] = answers_of(&call, &|_| {}).unwrap();
    let both = merged(&["cuda", "host"], &[&device, &host]).unwrap();
    assert_eq!(both.meta_source, "");
}

/// The members of the caller surface a key could move (table of the specification, less the ones a text changes by itself: the
/// digest, the dispatch group digests and the marks of the mutables).
const SURFACE: [&str; 44] = [
    "scalar_type",
    "address_bytes",
    "door_made",
    "derived",
    "finish",
    "planes",
    "plane_names",
    "plane_outputs",
    "planes_written",
    "arg_spec",
    "arg_widths",
    "arg_shapes",
    "arg_dtypes",
    "arg_mirrors",
    "slots",
    "slot_shapes",
    "reads_first",
    "buffers",
    "param_planes",
    "zeroed_outputs",
    "counts",
    "winners",
    "gradient_of",
    "cotangent_of",
    "tangent_of",
    "next_of",
    "adjoint_like",
    "run_stores",
    "gather_mats",
    "broadcast",
    "steps_plane",
    "terminated_readonly",
    "sorted_inputs",
    "index_planes",
    "plane_meta",
    "plane_axes",
    "records",
    "rows",
    "param_shapes",
    "unused_planes",
    "lanes",
    "refine_planes",
    "time_planes",
    "keyed",
];

/// `value` without the `digest` members of its objects: a unit a description names is named by its digest, which each target states
/// for its own entry.
fn without_digests(value: &Json) -> Json {
    match value {
        Json::Obj(members) => Json::Obj(
            members
                .iter()
                .filter(|(name, _)| name != "digest")
                .map(|(name, member)| (name.clone(), without_digests(member)))
                .collect(),
        ),
        Json::Arr(items) => Json::Arr(items.iter().map(without_digests).collect()),
        other => other.clone(),
    }
}

/// The caller surface of an answer built alone: the unit names and, of each unit's top-level description, the members of `SURFACE`.
fn surface_of(target: &str, answer: &str) -> Json {
    let alone = merged(&[target], &[answer]).unwrap();
    let units = alone.units.iter().map(|unit| {
        let top = viewed(&description_of(unit).unwrap_or(Json::Null), target);
        let mut held: Vec<(String, Json)> = SURFACE
            .iter()
            .filter_map(|name| {
                top.get(name)
                    .map(|member| ((*name).to_string(), without_digests(member)))
            })
            .collect();
        // the stage list: each stage's unit (its digest is the target's own, as the top level's is)
        if let Some(Json::Arr(stages)) = top.get("stages") {
            let listed = stages
                .iter()
                .map(|s| s.get("kernel").cloned().unwrap_or(Json::Null));
            held.push(("stages".into(), Json::Arr(listed.collect())));
        }
        (unit.meta.name.clone(), Json::Obj(held))
    });
    canon(&Json::Obj(units.collect()))
}

/// `key` stated with a value that is not its default.
fn stating(key: &str, settings: &mut Settings) {
    use aether_contract::types::FoldForm;
    use raptor_wings::blocks::LinalgForm;
    match key {
        "fold_form" => settings.fold_form = FoldForm::Rolled,
        "wide_form" => settings.wide_form = WideForm::Thread,
        "linalg_form" => settings.linalg_form = LinalgForm::Thread,
        "route_to_ordered" => settings.route_to_ordered = true,
        "exports" => settings.exports = Some([4096; 5]),
        "literal_table" => settings.literal_table = true,
        "auto_segmented_set" => settings.auto_segmented_set = true,
        "team_threads" => settings.team_threads = 64,
        "launch_bounds" => settings.launch_bounds = Some((128, 2)),
        "fold_rows" => settings.fold_rows = Some(4),
        "warps" => settings.warps = 8,
        "fast_entries" => settings.fast_entries = true,
        other => panic!("a setting key the test does not know: {other}"),
    }
}

/// The kinds a card document states for its keys, as `(key, kind)`.
fn kinds_of(documents: &[(&'static str, &'static str)], file: &str) -> Vec<(String, String)> {
    let card = Contract::parse(aerie_replay::text_of(documents, file))
        .unwrap()
        .0;
    let Some(Json::Obj(kinds)) = card.get("settings") else {
        panic!("{file}: `settings` is not an object of key and kind");
    };
    kinds
        .iter()
        .map(|(key, kind)| {
            (
                key.clone(),
                kind.str().expect("a kind is a word").to_string(),
            )
        })
        .collect()
}

/// A key changes the caller surface exactly when its card says `surface`: each declared key is stated for one library, and the
/// surface of its answer is compared with the answer to a request that does not state it, over every kernel of the corpus.
#[test]
fn the_kind_of_every_declared_key_is_the_one_its_card_states() {
    use aerie_lowering::backend::Backend;
    let cards = [
        (
            Target::Host,
            kinds_of(aerie_cpu_lib::Cpu.documents(), "build.json"),
        ),
        (
            Target::Device,
            kinds_of(aerie_cuda_lib::Cuda.documents(), "cuda_build.json"),
        ),
    ];
    let mut wrong = vec![];
    let embedded = kinds_of(aerie_embedded_c_lib::CBackend.documents(), "build.json");
    if embedded != cards[0].1 {
        wrong.push("the embedded-c card states other kinds than the host card".to_string());
    }
    for (target, kinds) in &cards {
        let id = if *target == Target::Device {
            "cuda"
        } else {
            "host"
        };
        for (key, kind) in kinds {
            let mut moved = false;
            for call in corpus() {
                let ask = |stated: bool| {
                    let mut request = typed::request_for(&call, *target, true);
                    if stated {
                        stating(key, &mut request.settings);
                    }
                    typed::run_on(&call, &request, Some(ARCH)).map(|a| a.to_json())
                };
                let (Ok(with), Ok(without)) = (ask(true), ask(false)) else {
                    continue;
                };
                moved |= surface_of(id, &with) != surface_of(id, &without);
            }
            let measured = if moved { "surface" } else { "text" };
            if measured != kind {
                wrong.push(format!(
                    "{id}: {key} is {kind} in its card, measured {measured}"
                ));
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}
