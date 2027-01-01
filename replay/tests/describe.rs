//! The description of a unit the lowering fills before any build, over every kernel of the fixture
//! (`tests/data/typed_calls.jsonl`): the description reads back under the record's own rules, states the unit's meta (its name,
//! slots, address width and the records of its targets) and the relations the request states, and the merge joins the
//! descriptions of the libraries' answers in the plan's order and states the backend that loads the build.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod merge_input;
mod typed;
use aerie_lowering::lower::request::{DerivativeTag, KernelAnswer, RelationKind, Steps};
use aerie_lowering::lower::unit_meta::DerivedRole;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};
use codec::json::{parse, J};

fn description_of(unit: &aerie_lowering::lower::request::UnitAnswer) -> J {
    parse(unit.description.as_ref().expect("a description")).expect("it is JSON")
}

fn names(list: &J) -> Vec<&str> {
    list.arr().iter().filter_map(J::str).collect()
}

fn keys(object: &J) -> Vec<&str> {
    object.obj().iter().map(|(k, _)| &**k).collect()
}

#[test]
fn the_description_of_every_unit_of_the_fixture_states_its_meta() {
    let mut related = 0;
    for call in typed::calls() {
        let request = typed::request_for(&call, Target::Host, false);
        let answer = typed::lowered(&call, false);
        // every description reads back under the record's own rules (no member twice, none unknown)
        let reread = KernelAnswer::from_json(&answer.to_json())
            .unwrap_or_else(|why| panic!("{}: {}", call.name, why.reason));
        assert_eq!(reread, answer, "{}", call.name);
        for unit in &answer.units {
            let description = description_of(unit);
            let width = description.get("address_bytes").expect("address_bytes");
            assert_eq!(width.int(), i64::from(unit.meta.address_bytes));
            // the made slots of a held plane are the door's, stated apart from the slots a caller binds
            let held: Vec<&str> = description.get("held_slots").map_or_else(Vec::new, names);
            let slots: Vec<&str> = unit
                .meta
                .body
                .slots
                .iter()
                .map(|s| s.name.as_str())
                .filter(|name| !held.contains(name))
                .collect();
            assert_eq!(
                names(description.get("slots").expect("slots")),
                slots,
                "{}",
                call.name
            );
            let planes = names(description.get("planes").expect("planes"));
            assert!(
                planes.windows(2).all(|w| w[0] < w[1]),
                "{}: sorted, once each",
                call.name
            );
            let records: Vec<&str> = unit.meta.targets.iter().map(|r| r.key.as_str()).collect();
            assert_eq!(
                keys(description.get("targets").unwrap()),
                records,
                "{}",
                call.name
            );
            assert!(description
                .get("launch")
                .is_some_and(|l| l.get("box").is_none()));
            for relation in &request.relations {
                let member = match relation.kind {
                    RelationKind::Gradient => "gradient_of",
                    RelationKind::Tangent => "tangent_of",
                    RelationKind::Cotangent => "cotangent_of",
                    RelationKind::Next => "next_of",
                    RelationKind::AdjointLike => "adjoint_like",
                };
                if slots.contains(&relation.plane.as_str()) {
                    let stated = description.get(member).and_then(|m| m.get(&relation.plane));
                    assert_eq!(
                        stated.and_then(J::str),
                        Some(relation.of.as_str()),
                        "{}",
                        call.name
                    );
                    related += 1;
                }
            }
        }
    }
    assert!(
        related > 0,
        "no call of the fixture states a relation the units bind"
    );
}

/// Oracle: the request's `steps`. A unit that finishes samples states a fixed count as that number and no cap, and an auto
/// count as `"auto"` with the request's cap.
#[test]
fn the_launch_of_a_description_states_its_sample_space_and_no_lane_space() {
    let mut seen = 0;
    for call in typed::calls() {
        for unit in &typed::lowered(&call, false).units {
            let description = description_of(unit);
            let launch = description.get("launch").expect("a launch");
            let members = keys(launch);
            assert!(
                !members.contains(&"lane_space"),
                "{}: {members:?}",
                call.name
            );
            let space = launch.get("sample_space").unwrap_or_else(|| {
                panic!(
                    "{}: {}: no sample_space in {members:?}",
                    call.name, unit.meta.name
                )
            });
            assert!(space.get("axes").is_some() && space.get("group").is_some());
            seen += 1;
        }
    }
    assert!(seen > 25, "{seen} units");
}

#[test]
fn the_finish_record_states_the_step_count_the_request_declares() {
    let mut fixed = 0;
    for call in typed::calls() {
        let request = typed::request_for(&call, Target::Host, false);
        let answer = typed::lowered(&call, false);
        for unit in answer.units.iter().filter(|u| u.meta.finish.is_some()) {
            let description = description_of(unit);
            // the finish record follows the flag that says the unit writes its mask, as a binder reads the two together
            let order = keys(&description);
            let flag = order.iter().position(|k| *k == "terminated_readonly");
            let record = order.iter().position(|k| *k == "finish");
            assert_eq!(flag.map(|at| at + 1), record, "{}", call.name);
            let finish = description.get("finish").expect("finish");
            let (steps, most) = (finish.get("steps").unwrap(), finish.get("steps_max"));
            match request.steps.expect("a finishing kernel states its steps") {
                Steps::Fixed(n) => {
                    assert_eq!(steps.str(), None, "{}: a count, not a word", call.name);
                    assert_eq!(steps.int(), n, "{}", call.name);
                    assert!(most.is_none(), "{}: a fixed count has no cap", call.name);
                    fixed += 1;
                }
                Steps::Auto { max } => {
                    assert_eq!(steps.str(), Some("auto"), "{}", call.name);
                    assert_eq!(most.map(J::int), Some(max), "{}", call.name);
                }
            }
        }
    }
    assert!(
        fixed > 0,
        "no call of the fixture finishes with a fixed count"
    );
}

/// Oracle: the relations written into the request. A gradient accumulated at a looked-up plane's indices is a gradient, so the
/// description states it under `gradient_of` as well as under `adjoint_like`.
#[test]
fn an_adjoint_like_gradient_is_stated_among_every_gradient() {
    let (call, mut request, plane, of) = typed::calls()
        .into_iter()
        .find_map(|call| {
            let request = typed::request_for(&call, Target::Host, false);
            let row = request
                .relations
                .iter()
                .find(|r| r.kind == RelationKind::Gradient)?;
            let (plane, of) = (row.plane.clone(), row.of.clone());
            Some((call, request, plane, of))
        })
        .expect("a call of the fixture states a gradient");
    for row in request.relations.iter_mut().filter(|r| r.plane == plane) {
        row.kind = RelationKind::AdjointLike;
    }
    let answer = typed::run(&call, &request).unwrap();
    let described: Vec<J> = answer.units.iter().map(description_of).collect();
    for member in ["gradient_of", "adjoint_like"] {
        let stated = described
            .iter()
            .find_map(|d| d.get(member).and_then(|m| m.get(&plane)));
        assert_eq!(stated.and_then(J::str), Some(of.as_str()), "{member}");
    }
}

/// Oracle: the names the group's planes have in the units that bind them (the classify unit writes the class plane). Each branch
/// of a segmented group states the class and stale planes of its group by name, which the runtime makes for a branch that binds
/// neither, and the offsets plane it binds.
#[test]
fn a_segmented_branch_states_the_planes_of_its_group() {
    let mut branches = 0;
    let calls = typed::calls();
    let both = calls
        .iter()
        .flat_map(|call| [Target::Host, Target::Device].map(|t| (call, t)));
    for (call, target) in both {
        let Ok(answer) = typed::run(call, &typed::request_for(call, target, false)) else {
            continue;
        };
        let bound: Vec<&str> = answer
            .units
            .iter()
            .flat_map(|u| u.meta.body.slots.iter().map(|s| s.name.as_str()))
            .collect();
        for unit in &answer.units {
            let description = description_of(unit);
            for entry in description.get("dispatch").unwrap().arr() {
                let segmented = entry.get("strategy").and_then(J::str) == Some("segmented");
                if !segmented || entry.get("classify").is_none() {
                    continue;
                }
                let group = entry.get("name").and_then(J::str).unwrap();
                for member in ["class", "stale", "offsets"] {
                    let plane = format!("{group}_{member}");
                    let stated = entry.get(member).and_then(J::str);
                    assert_eq!(stated, Some(plane.as_str()), "{}: {member}", unit.meta.name);
                }
                assert!(bound.contains(&format!("{group}_class").as_str()));
                branches += 1;
            }
        }
    }
    assert!(
        branches > 0,
        "no unit of the fixture is a branch of a segmented group"
    );
}

/// Oracle: the group's units. Every dispatch entry states whether its selector is static and the slots the selector reads: a
/// group with a classify unit has a static selector (nothing the kernel writes moves it), one with a sweep unit has not, and
/// each slot read is a role and the name of a plane some unit of the kernel binds.
#[test]
fn every_dispatch_entry_states_its_selector() {
    let mut entries = 0;
    for call in typed::calls() {
        let answer = typed::lowered(&call, false);
        let bound: Vec<&str> = answer
            .units
            .iter()
            .flat_map(|u| u.meta.body.slots.iter().map(|s| s.name.as_str()))
            .collect();
        for unit in &answer.units {
            let description = description_of(unit);
            for entry in description.get("dispatch").unwrap().arr() {
                let at = |m: &str| {
                    entry
                        .get(m)
                        .unwrap_or_else(|| panic!("{}: no {m}", unit.meta.name))
                };
                let fixed = matches!(at("static_selector"), J::Bool(true));
                if entry.get("classify").is_some() {
                    assert!(fixed, "{}", unit.meta.name);
                }
                if entry.get("sweep").is_some() {
                    assert!(!fixed, "{}", unit.meta.name);
                }
                for pair in at("selector_reads").arr() {
                    let pair = names(pair);
                    assert_eq!(pair.len(), 2, "{}", unit.meta.name);
                    assert!(bound.contains(&pair[1]), "{}: {pair:?}", unit.meta.name);
                }
                entries += 1;
            }
        }
    }
    assert!(entries > 0, "no unit of the fixture has a dispatch group");
}

/// Oracle: the group's own record of its selector. The unit that classifies a segmented group binds the planes its selector reads
/// to choose each sample's class, and states them as its index planes: those slots of the unit that the group's `selector_reads`
/// name.
#[test]
fn the_classify_unit_of_a_segmented_group_states_the_planes_its_selector_reads_as_index_planes() {
    let mut classifiers = 0;
    for call in typed::calls() {
        let answer = typed::lowered(&call, false);
        for unit in &answer.units {
            let Some(own) = unit.meta.body.dispatches.iter().find(|d| {
                d.strategy == aerie_lowering::lower::unit_meta::DispatchStrategy::Segmented
                    && d.classify.is_none()
                    && d.branches.is_empty()
                    && d.class_slot.is_some()
            }) else {
                continue;
            };
            let read = |name: &str| own.selector_reads.iter().any(|pair| pair[1] == name);
            let bound: Vec<&str> = unit
                .meta
                .body
                .slots
                .iter()
                .map(|s| s.name.as_str())
                .filter(|name| read(name))
                .collect();
            assert!(!bound.is_empty(), "{}", unit.meta.name);
            let description = description_of(unit);
            let stated = description
                .get("index_planes")
                .unwrap_or_else(|| panic!("{}: no index_planes", unit.meta.name));
            assert_eq!(names(stated), bound, "{}", unit.meta.name);
            classifiers += 1;
        }
    }
    assert!(classifiers > 0, "no unit of the fixture classifies a group");
}

/// The steps the taping twins of the fixture keep: `STEPS_PER_RECORD` of `tests/data/regen_typed_calls.py`, which built them.
const FIXTURE_WINDOW: i64 = 8;

/// A derived unit as the kernel's unit lists it: its role, its unit's name and the steps a taping twin keeps.
type Listed<'a> = (&'a str, &'a str, Option<i64>);

#[test]
fn the_kernel_unit_lists_each_derived_unit_by_role_name_and_digest_and_a_twin_with_its_window() {
    let expected: [(&str, &[Listed]); 2] = [
        (
            "pend_recorded_host",
            &[
                ("tape", "pend_tape", Some(FIXTURE_WINDOW)),
                ("step_vjp", "pend_step_vjp", None),
            ],
        ),
        (
            "keyed_store_reversed_host",
            &[("step_vjp", "keyed_store_vjp", None)],
        ),
    ];
    for (line, units) in expected {
        let call = typed::calls().into_iter().find(|c| c.name == line).unwrap();
        let answer = typed::lowered(&call, false);
        let digest_of = |name: &str| {
            let unit = answer.units.iter().find(|u| u.meta.name == name).unwrap();
            unit.meta.digest.clone()
        };
        let listed = description_of(&answer.units[0]);
        let records = listed.get("derived").map_or(&[][..], J::arr);
        assert_eq!(records.len(), units.len(), "{line}: {records:?}");
        for (record, (role, kernel, window)) in records.iter().zip(units) {
            assert_eq!(record.get("role").and_then(J::str), Some(*role), "{line}");
            assert_eq!(
                record.get("kernel").and_then(J::str),
                Some(*kernel),
                "{line}"
            );
            assert_eq!(
                record.get("digest").and_then(J::str),
                Some(digest_of(kernel).as_str()),
                "{line}"
            );
            assert_eq!(record.get("window").map(J::int), *window, "{line}");
            assert!(
                record.get("events").is_none(),
                "{line}: a unit of a plain run"
            );
        }
        for unit in &answer.units[1..] {
            assert!(
                description_of(unit).get("derived").is_none(),
                "{line}: only the kernel's unit lists them"
            );
        }
    }
}

#[test]
fn the_jump_record_of_a_derivative_tag_reaches_the_description_as_stated() {
    let call = typed::calls().into_iter().next().unwrap();
    let mut request = typed::request_for(&call, Target::Host, false);
    let record = r#"{"rule":"spread","cells":["jump_near0","jump_sd0_2"],"h":null}"#;
    let mut text = request.to_json();
    let tag = format!(r#""derivative":{{"kind":"Vjp","wrt":["t"],"primal":"p","jump":{record}}},"#);
    text = text.replacen('{', &format!("{{{tag}"), 1);
    request = aerie_lowering::lower::request::KernelRequest::from_json(&text)
        .unwrap_or_else(|why| panic!("{}", why.reason));
    let answer = typed::run(&call, &request).unwrap();
    let stated = description_of(&answer.units[0]);
    let jump = stated.get("derivative").and_then(|t| t.get("jump"));
    assert_eq!(
        jump.and_then(|j| j.get("rule")).and_then(J::str),
        Some("spread")
    );
    assert_eq!(
        jump.and_then(|j| j.get("cells")).map(names),
        Some(vec!["jump_near0", "jump_sd0_2"])
    );
    assert!(jump
        .and_then(|j| j.get("h"))
        .is_some_and(|h| matches!(h, J::Null)));
}

/// Oracle: the record written into the request. The reverse choice of a derivative over a fused step reaches the description as
/// the caller stated it, and a choice that is no object is refused naming it.
#[test]
fn the_reverse_choice_of_a_derivative_tag_reaches_the_description_as_stated() {
    let call = typed::calls().into_iter().next().unwrap();
    let text = typed::request_for(&call, Target::Host, false).to_json();
    let tagged = |choice: &str| {
        let tag = format!(
            r#""derivative":{{"kind":"Vjp","wrt":["t"],"primal":"p","steps_reverse":{choice}}},"#
        );
        aerie_lowering::lower::request::KernelRequest::from_json(&text.replacen(
            '{',
            &format!("{{{tag}"),
            1,
        ))
    };
    let request =
        tagged(r#"{"choice":"fused","steps":4}"#).unwrap_or_else(|why| panic!("{}", why.reason));
    let answer = typed::run(&call, &request).unwrap();
    let stated = description_of(&answer.units[0]);
    let choice = stated
        .get("derivative")
        .and_then(|t| t.get("steps_reverse"));
    assert_eq!(
        choice.and_then(|c| c.get("choice")).and_then(J::str),
        Some("fused")
    );
    assert_eq!(choice.and_then(|c| c.get("steps")).map(J::int), Some(4));
    let why = tagged("3").expect_err("refused").reason;
    assert!(why.contains("steps_reverse"), "{why}");
}

#[test]
fn a_derived_unit_states_the_derivative_tag_of_its_own_entry_and_never_the_kernels() {
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "pend_recorded_host")
        .unwrap();
    let mut request = typed::request_for(&call, Target::Host, false);
    let tag = |primal: &str| DerivativeTag {
        kind: "Vjp".into(),
        wrt: vec!["theta".into()],
        primal: primal.into(),
        primal_unit: None,
        jump: None,
        steps_reverse: None,
    };
    // the kernel is itself a derivative of another; its step vjp is a derivative of the kernel, and its twin is none
    request.derivative = Some(tag("pend_source"));
    let vjp = request
        .derived
        .iter_mut()
        .find(|k| k.role == DerivedRole::StepVjp)
        .unwrap();
    vjp.request.derivative = Some(tag("pend"));
    let answer = typed::run(&call, &request).unwrap();
    let tag_of = |name: &str| {
        let unit = answer.units.iter().find(|u| u.meta.name == name).unwrap();
        description_of(unit).get("derivative").map(|t| {
            let primal = t.get("primal").and_then(J::str).unwrap_or("");
            (primal.to_string(), names(t.get("wrt").unwrap()).join(","))
        })
    };
    assert_eq!(tag_of("pend"), Some(("pend_source".into(), "theta".into())));
    assert_eq!(
        tag_of("pend_step_vjp"),
        Some(("pend".into(), "theta".into()))
    );
    assert_eq!(tag_of("pend_tape"), None);
}

/// The answers of the two libraries to the first call that has a unit with a text, and the merge input over them.
fn both_answers() -> (KernelAnswer, KernelAnswer) {
    let call = typed::calls().into_iter().next().unwrap();
    let lead = typed::request_for(&call, Target::Device, false);
    let device = typed::run(&call, &lead).unwrap();
    let beside = typed::request_for(&call, Target::Host, false);
    let host = typed::run(&call, &beside).unwrap();
    (device, host)
}

#[test]
fn the_merged_description_has_the_targets_by_id_and_the_backend_that_loads_from_the_plan() {
    let (device, host) = both_answers();
    let (d, h) = (device.to_json(), host.to_json());
    for order in [["cuda", "host"], ["host", "cuda"]] {
        let input = merge_input::input(&order, &[&h, &d])
            .replace("\"loads\":null", "\"loads\":\"lib_loader\"")
            .replace("\"loads_backend\":null", "\"loads_backend\":\"lib-loader\"");
        let merged =
            KernelAnswer::from_json(&aerie_lowering::lower::merge(&input).unwrap()).unwrap();
        let description = description_of(&merged.units[0]);
        assert_eq!(keys(description.get("targets").unwrap()), ["cuda", "host"]);
        assert_eq!(
            description.get("loads").and_then(J::str),
            Some("lib-loader"),
            "the description states the backend as a user reads it"
        );
    }
}

#[test]
fn a_merge_of_answers_that_do_not_describe_a_unit_alike_is_refused_by_name() {
    let (device, host) = both_answers();
    let order = ["cuda", "host"];
    let refused = |a: &KernelAnswer, b: &KernelAnswer| {
        aerie_lowering::lower::merge(&merge_input::input(&order, &[&a.to_json(), &b.to_json()]))
            .unwrap_err()
            .reason
    };
    let mut bare = host.clone();
    bare.units[0].description = None;
    let one = refused(&device, &bare);
    assert!(one.contains("only one answer describes the unit"), "{one}");
    let mut wider = host.clone();
    let text = wider.units[0].description.take().unwrap();
    wider.units[0].description =
        Some(text.replacen("\"address_bytes\":4", "\"address_bytes\":8", 1));
    let unalike = refused(&device, &wider);
    assert!(unalike.contains("do not describe the unit"), "{unalike}");
    let mut twice = device.clone();
    let rekeyed = device.units[0].description.clone().unwrap();
    twice.units[0].description = Some(rekeyed.replace("\"cuda\":{", "\"host\":{"));
    let clash = refused(&twice, &host);
    assert!(clash.contains("two answers describe the target"), "{clash}");
}

#[test]
fn an_answer_whose_description_states_a_member_nobody_defined_is_refused_by_name() {
    let (_, host) = both_answers();
    let written = host.to_json();
    let hostile = written.replacen(
        "\"description\":{",
        "\"description\":{\"schema_version\":1,",
        1,
    );
    assert_ne!(hostile, written);
    let why = KernelAnswer::from_json(&hostile).unwrap_err().reason;
    assert!(why.contains("schema_version"), "{why}");
    // a null description is none, as every optional member of an answer is; a list, an empty object and a number are refused
    for bad in ["[]", "{}", "3"] {
        let hostile = with_description(&written, bad);
        assert!(KernelAnswer::from_json(&hostile).is_err(), "{bad}");
    }
    let none = KernelAnswer::from_json(&with_description(&written, "null")).unwrap();
    assert!(none.units[0].description.is_none());
}

/// The answer text with the description of its first unit replaced by the JSON text `replacement`.
fn with_description(answer: &str, replacement: &str) -> String {
    let mut parsed = Contract::parse(answer).unwrap().0;
    let replacement = Contract::parse(replacement).unwrap().0;
    let Json::Obj(members) = &mut parsed else {
        panic!("an object")
    };
    let units = members.iter_mut().find(|(n, _)| n == "units").unwrap();
    let Json::Arr(units) = &mut units.1 else {
        panic!("a list")
    };
    let Json::Obj(unit) = &mut units[0] else {
        panic!("an object")
    };
    unit.iter_mut().find(|(n, _)| n == "description").unwrap().1 = replacement;
    parsed.to_text()
}
