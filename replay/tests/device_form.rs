//! The cut of a kernel is made once and is the shared description; a form only the device writes (a warp per sample) is applied by the
//! device library to its own text, whatever other libraries share the build.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod merge_input;
mod typed;
use aerie_lowering::lower::request::{KernelAnswer, KernelRequest, UnitAnswer, WideForm};
use aerie_lowering::lower::unit_meta::Wire;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};

/// The device the eigen solve is split for: one whose warp rows the card lists.
const ARCH: &str = "sm_75";

/// The host library lowers a call beside a device, as the library of a build of both: the leading device library states the cut.
fn host_beside_a_device(call: &typed::Call) -> Result<KernelAnswer, String> {
    let lead = typed::request_for(call, Target::Device, true);
    let lead = typed::run(call, &lead)?;
    let mut request = typed::request_for(call, Target::Host, true);
    request.peer = lead.peer.map(|record| ("cuda".to_string(), record));
    typed::run(call, &request)
}

/// The host text of a build with a device is the host text of the host alone: what a device writer places is no business of the
/// host library, which places for its own text from its own card.
#[test]
fn the_host_text_beside_a_device_is_the_host_text_alone_for_every_call_of_the_fixture() {
    let mut differ = vec![];
    for call in typed::calls() {
        let alone = typed::run(&call, &typed::request_for(&call, Target::Host, true)).unwrap();
        let beside = host_beside_a_device(&call).unwrap();
        if texts(&alone) != texts(&beside) {
            differ.push(call.name.clone());
        }
    }
    assert!(
        differ.is_empty(),
        "the host text differs beside a device for {differ:?}"
    );
}

/// A request that still states the writers of its companions or the companions is refused by the member: no library reads
/// another's record.
#[test]
fn a_request_stating_writers_or_companions_is_refused_by_the_member() {
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == KERNEL)
        .unwrap();
    let good = typed::request_for(&call, Target::Device, true).to_json();
    for (member, value) in [
        ("companions", r#"["host"]"#),
        ("writers", r#"{"host":"{}"}"#),
    ] {
        let text = good.replacen('{', &format!("{{\"{member}\":{value},"), 1);
        let why = KernelRequest::from_json(&text).expect_err("refused").reason;
        assert!(why.contains(&format!("request key {member}")), "{why}");
    }
}

/// The plain wide kernel the fixture lowers for the device, which the device writes as a warp per sample when it is alone.
const KERNEL: &str = "fill_mask_device";

/// What the library of `target` answers to the kernel, as the library of a build beside a host (`beside`) or of its own.
fn answer(target: Target, beside: bool, form: WideForm) -> Result<KernelAnswer, String> {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == KERNEL)
        .expect("a line of the fixture");
    let mut request = typed::request_for(&call, target, true);
    request.settings.wide_form = form;
    if beside {
        match target {
            Target::Device => {}
            Target::Host => {
                // the leading library states the cut the host library lowers to
                let lead = answer(Target::Device, true, WideForm::Auto)?;
                request.peer = lead.peer.map(|record| ("cuda".to_string(), record));
            }
        }
    }
    typed::run(&call, &request)
}

fn texts(answer: &KernelAnswer) -> Vec<String> {
    let units = answer.units.iter();
    units
        .flat_map(|u| u.texts.iter().map(|t| t.text.clone()))
        .collect()
}

/// The description of the unit without the records of its targets, its stages' included: the members every library of the build
/// must state alike.
fn shared(answer: &KernelAnswer) -> String {
    fn bare(value: &mut Json) {
        match value {
            Json::Obj(members) => {
                members.retain(|(name, _)| name != "targets");
                for (_, member) in members {
                    bare(member);
                }
            }
            Json::Arr(items) => {
                for item in items {
                    bare(item);
                }
            }
            _ => {}
        }
    }
    let text = answer.units[0].description.clone().expect("a description");
    let mut parsed = Contract::parse(&text).unwrap().0;
    bare(&mut parsed);
    parsed.to_text()
}

#[test]
fn a_two_target_build_writes_the_device_unit_as_the_device_alone_does() {
    let alone = answer(Target::Device, false, WideForm::Auto).unwrap();
    let beside = answer(Target::Device, true, WideForm::Auto).unwrap();
    assert_eq!(texts(&beside), texts(&alone));
}

#[test]
fn the_thread_form_of_the_device_is_the_same_text_beside_a_host_and_alone() {
    let alone = answer(Target::Device, false, WideForm::Thread).unwrap();
    let beside = answer(Target::Device, true, WideForm::Thread).unwrap();
    assert_eq!(texts(&beside), texts(&alone));
    assert!(
        beside.units.iter().all(|unit| unit.own_form.is_none()),
        "the thread form fixes no launch of its own"
    );
}

/// The threads of a block the text of the warp form was written for: the stride of its block-wide copy loop, `hawk_c += <threads>`.
fn block_of_text(answer: &KernelAnswer) -> i64 {
    let text = texts(answer).into_iter().next().expect("a text");
    let at = text
        .find("hawk_c += ")
        .expect("the warp text strides its copy by the block");
    let digits: String = text[at + "hawk_c += ".len()..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().expect("a number")
}

/// The member `name` of the record of the target `cuda` in the unit's description.
fn cuda_record(answer: &KernelAnswer, name: &str) -> Option<Json> {
    let text = answer.units[0].description.clone().expect("a description");
    let parsed = Contract::parse(&text).unwrap().0;
    let Json::Obj(members) = parsed.get("targets").expect("targets").clone() else {
        panic!("targets is an object");
    };
    let (_, record) = members.into_iter().find(|(id, _)| id == "cuda")?;
    let Json::Obj(record) = record else {
        panic!("a record")
    };
    record
        .into_iter()
        .find(|(member, _)| member == name)
        .map(|(_, value)| value)
}

#[test]
fn the_block_the_text_was_written_for_is_the_block_the_description_and_the_meta_state() {
    for (beside, form) in [
        (false, WideForm::Auto),
        (true, WideForm::Auto),
        (false, WideForm::Team),
        (true, WideForm::Team),
    ] {
        let answer = answer(Target::Device, beside, form).unwrap();
        let written = block_of_text(&answer);
        let what = format!("beside a host {beside}, form {form:?}");
        assert!(written > 0, "{what}: the text states a block");
        assert_eq!(
            answer.units[0].meta.launch.block, written,
            "{what}: the meta's block"
        );
        let described = cuda_record(&answer, "block")
            .unwrap_or_else(|| panic!("{what}: no block in the record of cuda"));
        assert_eq!(
            described.to_text(),
            written.to_string(),
            "{what}: the description's block"
        );
        let team = cuda_record(&answer, "team")
            .unwrap_or_else(|| panic!("{what}: no team in the record of cuda"));
        let field = |name: &str| {
            team.get(name)
                .and_then(|n| n.to_text().parse::<i64>().ok())
                .unwrap_or(0)
        };
        assert_eq!(field("threads"), written, "{what}: the team's threads");
        assert_eq!(
            field("threads"),
            32 * field("lanes") * field("warps"),
            "{what}: threads are lanes times warps of 32"
        );
    }
}

#[test]
fn the_merged_answer_states_the_block_in_the_record_of_the_device_and_in_the_meta() {
    for (order, beside) in [(vec!["cuda"], false), (vec!["cuda", "host"], true)] {
        let lead = answer(Target::Device, beside, WideForm::Auto).unwrap();
        let mut given = vec![lead.to_json()];
        if beside {
            given.push(
                answer(Target::Host, true, WideForm::Auto)
                    .unwrap()
                    .to_json(),
            );
        }
        let given: Vec<&str> = given.iter().map(String::as_str).collect();
        let merged = aerie_lowering::lower::merge(&merge_input::input(&order, &given)).unwrap();
        let merged = KernelAnswer::from_json(&merged).unwrap();
        let written = block_of_text(&lead);
        let what = format!("targets {order:?}");
        assert_eq!(
            merged.units[0].meta.launch.block, written,
            "{what}: the merged meta's block"
        );
        let described = cuda_record(&merged, "block")
            .unwrap_or_else(|| panic!("{what}: no block in the merged record of cuda"));
        assert_eq!(
            described.to_text(),
            written.to_string(),
            "{what}: the merged description's block"
        );
    }
}

/// What the library of `target` answers to the values-only eigen solve of 32 rows in float32 for a device of architecture `ARCH`,
/// alone or as a library of a build beside the other target.
fn eigh(target: Target, beside: bool) -> Result<KernelAnswer, String> {
    let call = typed::eigh_values_32();
    let mut request = typed::request_for(&call, target, true);
    if beside {
        match target {
            Target::Device => {}
            Target::Host => {
                let lead = eigh(Target::Device, true)?;
                request.peer = lead.peer.map(|record| ("cuda".to_string(), record));
            }
        }
    }
    typed::run_on(&call, &request, Some(ARCH))
}

fn unit_names(answer: &KernelAnswer) -> Vec<String> {
    answer.units.iter().map(|u| u.meta.name.clone()).collect()
}

/// The units the device splits the values-only eigen solve into do not depend on a host writer beside it.
#[test]
fn the_stages_of_the_device_are_the_same_beside_a_host_writer_and_alone() {
    let alone = eigh(Target::Device, false).unwrap();
    assert!(
        unit_names(&alone).len() > 1,
        "the device splits the solve into stages alone"
    );
    let beside = eigh(Target::Device, true).unwrap();
    assert_eq!(unit_names(&beside), unit_names(&alone));
    assert_eq!(texts(&beside), texts(&alone));
}

/// The answers of the two libraries of the build merge: the device states its stages, the host its one unit.
#[test]
fn the_answers_of_a_device_that_splits_and_a_host_that_does_not_merge() {
    let device = eigh(Target::Device, true).unwrap();
    let host = eigh(Target::Host, true).unwrap();
    let both = [device.to_json(), host.to_json()];
    let both: Vec<&str> = both.iter().map(String::as_str).collect();
    let merged =
        aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &both)).unwrap();
    let merged = KernelAnswer::from_json(&merged).unwrap();
    let names = unit_names(&merged);
    for unit in unit_names(&device).iter().chain(&unit_names(&host)) {
        assert!(
            names.contains(unit),
            "the merged answer has {unit}: {names:?}"
        );
    }
}

/// The merge of the answers of the splitting device and the host that does not.
fn eigh_merged() -> (KernelAnswer, KernelAnswer, KernelAnswer) {
    let device = eigh(Target::Device, true).unwrap();
    let host = eigh(Target::Host, true).unwrap();
    let both = [device.to_json(), host.to_json()];
    let both: Vec<&str> = both.iter().map(String::as_str).collect();
    let merged =
        aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &both)).unwrap();
    (device, host, KernelAnswer::from_json(&merged).unwrap())
}

fn described(unit: &UnitAnswer) -> Json {
    Contract::parse(&unit.description.clone().unwrap())
        .unwrap()
        .0
}

/// The description of the entry unit states what a caller binds at its top level, as the host that does not split states it, and
/// the plan of the splitting device in its own record; the host's record states none.
#[test]
fn the_entry_states_the_caller_surface_and_the_stage_plan_of_the_device() {
    let (_, host, merged) = eigh_merged();
    let entry = merged
        .units
        .iter()
        .find(|u| u.meta.name == "la_eigh_values_32")
        .unwrap();
    let (shown, alone) = (described(entry), described(&host.units[0]));
    for member in ["planes", "arg_spec", "slots", "mutables", "planes_written"] {
        assert_eq!(
            shown.get(member).map(Json::to_text),
            alone.get(member).map(Json::to_text),
            "{member} is the caller's"
        );
    }
    assert!(
        shown.get("stages").is_none(),
        "the stage list is the plan's"
    );
    let targets = shown.get("targets").unwrap();
    let plan = targets
        .get("cuda")
        .and_then(|t| t.get("plan"))
        .expect("the plan of the device");
    for member in ["stages", "source", "cells", "exec_access"] {
        assert!(
            plan.get(member).is_some(),
            "the plan of the device states {member}"
        );
    }
    let host_plan = targets.get("host").and_then(|t| t.get("plan"));
    for member in ["stages", "source", "cells"] {
        assert!(
            host_plan.and_then(|p| p.get(member)).is_none(),
            "the host's plan states no {member}"
        );
    }
}

/// The set text of the one file a merged answer is linked into: what the file registers.
fn file_of(merged: &KernelAnswer) -> String {
    let units = merged.units.iter().map(|u| u.meta.put()).collect();
    let input = Json::Obj(vec![
        ("units".into(), Json::Arr(units)),
        (
            "answers".into(),
            Json::Arr(vec![Json::Num(merged.units.len().to_string())]),
        ),
    ]);
    aerie_lowering::lower::set_text(&input.to_text()).unwrap()
}

/// Each library embeds the unit as its own plan states it, and the build ask of the unit carries the meta of its target.
#[test]
fn each_library_embeds_the_units_it_lists_as_its_own_plan_states_them() {
    let (device, host, merged) = eigh_merged();
    let entry = merged
        .units
        .iter()
        .find(|u| u.meta.name == "la_eigh_values_32")
        .unwrap();
    let slots = |meta: &aerie_lowering::lower::unit_meta::UnitMeta| -> Vec<String> {
        meta.body.slots.iter().map(|s| s.name.clone()).collect()
    };
    assert_eq!(
        slots(&entry.meta.for_target("cuda")),
        slots(&device.units[1].meta)
    );
    assert_eq!(
        slots(&entry.meta.for_target("host")),
        slots(&host.units[0].meta)
    );
    assert_ne!(
        slots(&entry.meta.for_target("cuda")),
        slots(&entry.meta.for_target("host"))
    );
    // the one file registers the source unit the device lists; it holds no text of its own, so no target record
    let file = file_of(&merged);
    assert!(file.contains("la_eigh_values_32_source"));
    let source = merged
        .units
        .iter()
        .find(|u| u.meta.name == "la_eigh_values_32_source")
        .unwrap();
    assert_eq!(
        source.meta.targets.len(),
        0,
        "no record: the unit holds no text"
    );
    for call in &merged.builds {
        if call.unit == "la_eigh_values_32" {
            let meta = call.ask.get("meta").unwrap().to_text();
            let want = entry
                .meta
                .for_target(call.ask.get("key").unwrap().str().unwrap())
                .put()
                .to_text();
            assert_eq!(
                meta, want,
                "the build ask of the unit carries its target's meta"
            );
        }
    }
    assert!(merged.builds.iter().all(
        |c| c.unit != "la_eigh_values_32_2" || c.ask.get("key").unwrap().str() == Some("cuda")
    ));
}

/// What a caller binds is proven equal by member group: a library whose description states another value is refused by the member.
#[test]
fn a_description_that_differs_in_what_a_caller_binds_is_refused_by_the_member() {
    let device = answer(Target::Device, true, WideForm::Auto).unwrap();
    let host = answer(Target::Host, true, WideForm::Auto).unwrap();
    let merge = |host: &KernelAnswer| {
        let both = [device.to_json(), host.to_json()];
        let both: Vec<&str> = both.iter().map(String::as_str).collect();
        aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &both))
    };
    merge(&host).expect("the answers of one cut merge");
    let groups = [
        (
            "address_bytes",
            "\"address_bytes\":4",
            "\"address_bytes\":8",
        ),
        ("planes", "\"planes\":[", "\"planes\":[\"0extra\","),
        (
            "arg_spec",
            "\"arg_spec\":[",
            "\"arg_spec\":[[\"plane_in\",\"extra\"],",
        ),
        (
            "slot_shapes",
            "\"slot_shapes\":{",
            "\"slot_shapes\":{\"extra\":[],",
        ),
        ("kernel", "\"kernel\":\"", "\"kernel\":\"x"),
        (
            "reads_first",
            "\"reads_first\":[",
            "\"reads_first\":[\"0extra\",",
        ),
    ];
    for (member, from, to) in groups {
        let mut changed = host.clone();
        let text = changed.units[0].description.clone().unwrap();
        assert!(text.contains(from), "{member}: the description states it");
        changed.units[0].description = Some(text.replacen(from, to, 1));
        let why = merge(&changed).expect_err(member).reason;
        assert!(
            why.contains(member) && why.contains("differ"),
            "{member}: {why}"
        );
    }
    let mut changed = host.clone();
    changed.units[0].meta.address_bytes = 8;
    let why = merge(&changed).unwrap_err().reason;
    assert!(why.contains("address_bytes"), "{why}");
}

#[test]
fn the_shared_description_is_the_same_whatever_the_form() {
    let alone = answer(Target::Device, false, WideForm::Auto).unwrap();
    let beside = answer(Target::Device, true, WideForm::Auto).unwrap();
    let team = answer(Target::Device, false, WideForm::Team).unwrap();
    let host = answer(Target::Host, true, WideForm::Auto).unwrap();
    assert_eq!(shared(&beside), shared(&alone));
    assert_eq!(
        shared(&team),
        shared(&alone),
        "asking the form states the same cut"
    );
    let host_alone = answer(Target::Host, false, WideForm::Auto).unwrap();
    assert_eq!(
        shared(&host),
        shared(&host_alone),
        "the host library states what it states alone, whatever the device places"
    );
}

#[test]
fn wide_form_team_beside_a_host_is_refused_by_the_host_card_only() {
    answer(Target::Device, true, WideForm::Team)
        .expect("the device library builds team beside a host");
    let why = answer(Target::Host, true, WideForm::Team).unwrap_err();
    assert!(
        why.contains(r#"wide_form "team" is not one the target "host" builds"#),
        "{why}"
    );
}

/// The samples the launch the door derives from the stage's team covers: blocks of `ceil(n / (lanes * warps))`, each serving
/// `lanes * warps` samples (the grid of a team stage over lanes).
fn covered_by(team_lanes: i64, team_warps: i64, samples: i64) -> i64 {
    let per_block = team_lanes * team_warps;
    (samples + per_block - 1) / per_block * per_block
}

/// A unit written as a warp per sample states, in the record of its target and in the stage of its meta, the one team its text was
/// written for, and the launch the door derives from the meta covers every sample the caller binds.
#[test]
fn the_team_a_warp_text_was_written_for_is_the_team_of_its_stage_and_of_its_target_and_covers_the_samples(
) {
    let mut warp_units = 0;
    let mut wrong = vec![];
    for call in typed::calls() {
        for form in [WideForm::Auto, WideForm::Team] {
            let mut request = typed::request_for(&call, Target::Device, true);
            request.settings.wide_form = form;
            let Ok(answer) = typed::run(&call, &request) else {
                continue;
            };
            for unit in &answer.units {
                let record = described(unit);
                let Some(team) = record
                    .get("targets")
                    .and_then(|t| t.get("cuda"))
                    .and_then(|t| t.get("team"))
                else {
                    continue;
                };
                warp_units += 1;
                let number = |member: &str| team.get(member).and_then(Json::int);
                let (block, lanes, warps) = (number("threads"), number("lanes"), number("warps"));
                let stage = unit.meta.stages.iter().find_map(|s| s.team.as_ref());
                let what = format!("{} {form:?} {}", call.name, unit.meta.name);
                let Some(stage) = stage else {
                    wrong.push(format!(
                        "{what}: the stage states no team, the record states {team:?}"
                    ));
                    continue;
                };
                let stated = (
                    Some(stage.threads * stage.warps),
                    Some(stage.lanes),
                    Some(stage.warps),
                );
                if stated != (block, lanes, warps) {
                    wrong.push(format!(
                        "{what}: the stage runs {stated:?}, the record states {:?}",
                        (block, lanes, warps)
                    ));
                }
                if unit.meta.launch.block != stage.threads * stage.warps {
                    wrong.push(format!(
                        "{what}: the launch block is {}",
                        unit.meta.launch.block
                    ));
                }
                for samples in [1, 7, 64, 2048, 100_001] {
                    if covered_by(stage.lanes, stage.warps, samples) < samples {
                        wrong.push(format!("{what}: {samples} samples are not covered"));
                    }
                }
            }
        }
    }
    assert!(
        warp_units > 0,
        "a call of the fixture is written as a warp per sample"
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The cells of a description, by name, with whether each is the runtime's own (a cell only the stages of a text pass between
/// themselves).
fn cells_of(description: &Json) -> Vec<(String, bool)> {
    match description.get("cells") {
        Some(Json::Obj(cells)) => cells
            .iter()
            .map(|(name, cell)| (name.clone(), cell.get("internal").is_some()))
            .collect(),
        _ => vec![],
    }
}

/// A cell only the stages of one text pass between themselves is that text's: it is in the plan of its target, and no cell on
/// the caller surface is one that a target does not expose to a caller.
#[test]
fn no_cell_of_the_caller_surface_is_one_a_target_keeps_between_its_stages() {
    let mut wrong = vec![];
    let mut between = 0;
    for call in typed::calls() {
        let device = typed::run(&call, &typed::request_for(&call, Target::Device, true)).unwrap();
        let host = host_beside_a_device(&call).unwrap();
        let both = [device.to_json(), host.to_json()];
        let both: Vec<&str> = both.iter().map(String::as_str).collect();
        let merged =
            aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &both)).unwrap();
        for unit in &KernelAnswer::from_json(&merged).unwrap().units {
            let shown = described(unit);
            let on_surface = cells_of(&shown);
            let mut internal: Vec<String> = on_surface
                .iter()
                .filter(|c| c.1)
                .map(|c| c.0.clone())
                .collect();
            if let Some(Json::Obj(targets)) = shown.get("targets") {
                for (_, target) in targets {
                    let own = target.get("plan").map_or_else(Default::default, cells_of);
                    internal.extend(own.into_iter().filter(|c| c.1).map(|c| c.0));
                }
            }
            between += internal.len();
            for (name, _) in &on_surface {
                if internal.contains(name) {
                    wrong.push(format!(
                        "{}: {}: {name} is on the surface",
                        call.name, unit.meta.name
                    ));
                }
            }
        }
    }
    assert!(
        between > 0,
        "a call of the fixture has a cell between stages"
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The merge of the answers of a device whose card is known and a host beside it: what the card gives only the device (its
/// operation counts, its placement marks) is each target's own, so no call of the fixture is refused for it.
#[test]
fn a_device_with_a_known_card_and_a_host_beside_it_merge_for_every_call_of_the_fixture() {
    let mut refused = vec![];
    let mut own = 0;
    for call in typed::calls().into_iter().chain(typed::finishing_calls()) {
        let lead = typed::request_for(&call, Target::Device, true);
        let device = typed::run_on(&call, &lead, Some(ARCH)).unwrap();
        let mut request = typed::request_for(&call, Target::Host, true);
        request.peer = device
            .peer
            .clone()
            .map(|record| ("cuda".to_string(), record));
        let host = typed::run_on(&call, &request, None).unwrap();
        let merge = |host: &KernelAnswer| {
            let both = [device.to_json(), host.to_json()];
            let both: Vec<&str> = both.iter().map(String::as_str).collect();
            aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &both))
        };
        // what a caller binds still has to agree: a host that binds one more plane is refused by the member
        if typed::finishing_calls().iter().any(|c| c.name == call.name) {
            let mut stranger = host.clone();
            let unit = &mut stranger.units[0];
            let text = unit.description.clone().unwrap();
            unit.description = Some(text.replacen("\"planes\":[", "\"planes\":[\"0extra\",", 1));
            let why = merge(&stranger).expect_err(&call.name).reason;
            assert!(
                why.contains("planes") && why.contains("differ"),
                "{}: {why}",
                call.name
            );
        }
        match merge(&host) {
            Err(why) => refused.push(format!("{}: {}", call.name, why.reason)),
            Ok(merged) => {
                for unit in &KernelAnswer::from_json(&merged).unwrap().units {
                    let shown = described(unit);
                    let plan = shown
                        .get("targets")
                        .and_then(|t| t.get("host"))
                        .and_then(|t| t.get("plan"));
                    own += ["step_ops", "fp64_ops_ir", "entry_counts_finished"]
                        .iter()
                        .filter(|member| plan.is_some_and(|p| p.get(member).is_some()))
                        .count();
                }
            }
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
    assert!(own > 0, "a unit states a count only its device card gives");
}

/// The members of a description the merge states for the library that loads the unit, whatever else the build holds.
const STATED_BY_THE_MERGE: [&str; 3] = ["loads", "dispatch_costs", "targets"];

/// `value` without the members the merge states for the library that loads the unit, at any depth (a stage's own description
/// states them too).
fn without_stated_by_the_merge(value: &Json) -> Json {
    match value {
        Json::Arr(items) => Json::Arr(items.iter().map(without_stated_by_the_merge).collect()),
        Json::Obj(members) => Json::Obj(
            members
                .iter()
                .filter(|(name, _)| !STATED_BY_THE_MERGE.contains(&name.as_str()))
                .map(|(name, member)| (name.clone(), without_stated_by_the_merge(member)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The members of `description` a reader of the target `id` sees: the top level, each overlaid by the target's plan.
fn effective(description: &Json, id: &str) -> Vec<(String, String)> {
    let Json::Obj(top) = description else {
        return vec![];
    };
    let plan = description
        .get("targets")
        .and_then(|t| t.get(id))
        .and_then(|t| t.get("plan"));
    let mut members: Vec<(String, String)> = top
        .iter()
        .filter(|(name, _)| !STATED_BY_THE_MERGE.contains(&name.as_str()))
        .map(|(name, member)| {
            let held = plan.and_then(|p| p.get(name)).unwrap_or(member);
            (name.clone(), without_stated_by_the_merge(held).to_text())
        })
        .collect();
    if let Some(Json::Obj(own)) = plan {
        for (name, member) in own {
            if !members.iter().any(|(held, _)| held == name) {
                members.push((name.clone(), without_stated_by_the_merge(member).to_text()));
            }
        }
    }
    members.sort();
    members
}

/// The digest `hex` as the C source of a meta writes it: `0x00, 0x98, ...`.
fn digest_bytes(hex: &str) -> String {
    let pairs: Vec<String> = (0..hex.len())
        .step_by(2)
        .map(|at| format!("0x{}", &hex[at..at + 2]))
        .collect();
    pairs.join(", ")
}

/// The digest the description of `unit` states for the target `id`: the target's plan digest, else the unit's own.
fn described_digest(unit: &UnitAnswer, id: &str) -> String {
    let description = described(unit);
    let plan = description
        .get("targets")
        .and_then(|t| t.get(id))
        .and_then(|t| t.get("plan"))
        .and_then(|p| p.get("digest"))
        .and_then(Json::str);
    let own = description.get("digest").and_then(Json::str);
    plan.or(own).expect("a description states a digest").into()
}

/// The digest a library registers for a unit and the runtime matches by name is the one the description states for the target,
/// and the one the same unit built alone for that target states: one rule decides a target's digest, whoever else is in the build.
#[test]
fn the_digest_a_unit_meta_states_for_a_target_is_the_one_the_description_states_and_the_one_built_alone(
) {
    let mut differ = vec![];
    let mut checked = 0;
    let calls: Vec<_> = typed::calls()
        .into_iter()
        .chain(typed::finishing_calls())
        .collect();
    for (call, arch, device_leads) in calls.iter().flat_map(|call| {
        [ARCH, "sm_61"]
            .into_iter()
            .flat_map(move |arch| [true, false].map(|device_leads| (call, arch, device_leads)))
    }) {
        let device_alone = typed::request_for(call, Target::Device, true);
        let device_alone = typed::run_on(call, &device_alone, Some(arch)).unwrap();
        let host_alone = typed::request_for(call, Target::Host, true);
        let host_alone = typed::run_on(call, &host_alone, None).unwrap();
        // the leader is lowered alone; the other library lowers beside it, handed the leader's record
        let (lead_id, lead, other_target, other_arch) = if device_leads {
            ("cuda", &device_alone, Target::Host, None)
        } else {
            ("host", &host_alone, Target::Device, Some(arch))
        };
        let mut beside = typed::request_for(call, other_target, true);
        beside.peer = lead
            .peer
            .clone()
            .map(|record| (lead_id.to_string(), record));
        let other = typed::run_on(call, &beside, other_arch).unwrap();
        let order = if device_leads {
            ["cuda", "host"]
        } else {
            ["host", "cuda"]
        };
        let answers = [lead.to_json(), other.to_json()];
        let answers: Vec<&str> = answers.iter().map(String::as_str).collect();
        let merged = aerie_lowering::lower::merge(&merge_input::input(&order, &answers)).unwrap();
        let merged = KernelAnswer::from_json(&merged).unwrap();
        let file = file_of(&merged);
        for (id, alone) in [("cuda", &device_alone), ("host", &host_alone)] {
            for unit in &alone.units {
                let Some(joined) = merged.units.iter().find(|u| u.meta.name == unit.meta.name)
                else {
                    continue;
                };
                // a target that lists no record of the unit has no library holding it
                if joined.meta.record(id).is_none() {
                    continue;
                }
                checked += 1;
                let held = joined.meta.for_target(id).digest;
                let stated = described_digest(joined, id);
                let built = unit.meta.for_target(id).digest;
                // the C source the library of the target embeds states the unit under that digest, byte by byte
                let registered = file.contains(&digest_bytes(&held));
                if held != stated || held != built || !registered {
                    differ.push(format!(
                        "{} ({arch}, {order:?}): {} on {id}: meta {held}, description {stated}, alone {built}, registered {registered}",
                        call.name, unit.meta.name
                    ));
                }
            }
        }
    }
    assert!(checked > 0);
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// What a target states of a unit is what its library states of it built alone, member by member, whoever else is in the build:
/// the plan of a target is taken from its own answer, before anything is left off the surface.
#[test]
fn the_plan_of_every_target_of_a_two_target_build_is_the_plan_of_that_target_built_alone() {
    let mut differ = vec![];
    let mut units = 0;
    for call in typed::calls().into_iter().chain(typed::finishing_calls()) {
        let lead = typed::request_for(&call, Target::Device, true);
        let device = typed::run_on(&call, &lead, Some(ARCH)).unwrap();
        let host_alone = typed::request_for(&call, Target::Host, true);
        let host_alone = typed::run_on(&call, &host_alone, None).unwrap();
        let mut beside = typed::request_for(&call, Target::Host, true);
        beside.peer = device
            .peer
            .clone()
            .map(|record| ("cuda".to_string(), record));
        let host = typed::run_on(&call, &beside, None).unwrap();
        let both = [device.to_json(), host.to_json()];
        let both: Vec<&str> = both.iter().map(String::as_str).collect();
        let merged =
            aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &both)).unwrap();
        let merged = KernelAnswer::from_json(&merged).unwrap();
        for (id, alone) in [("cuda", &device), ("host", &host_alone)] {
            for unit in &alone.units {
                let Some(joined) = merged.units.iter().find(|u| u.meta.name == unit.meta.name)
                else {
                    differ.push(format!(
                        "{}: {} is not in the merge",
                        call.name, unit.meta.name
                    ));
                    continue;
                };
                units += 1;
                let (own, together) = (
                    effective(&described(unit), id),
                    effective(&described(joined), id),
                );
                for (name, member) in &own {
                    let held = together.iter().find(|(n, _)| n == name).map(|(_, m)| m);
                    // a unit that lists no target (the source of a split holds no text) has no plan to state a library's own
                    // wide layout in: its launch is the leader's
                    let planless = name == "launch"
                        && described(joined)
                            .get("targets")
                            .map(Json::to_text)
                            .as_deref()
                            == Some("{}");
                    if held != Some(member) && !planless {
                        differ.push(format!("{}: {} on {id}: {name}", call.name, unit.meta.name));
                    }
                }
            }
        }
    }
    assert!(units > 0);
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}
