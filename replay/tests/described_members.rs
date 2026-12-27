//! The members of a unit's description that a binder reads besides the meta's own records, over the kernels of the fixture
//! (`tests/data/typed_calls.jsonl`): the slot tables every unit states, the members the request's declared planes and run-stored
//! planes carry, and the refusal by name of a request whose plane facts are malformed.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod typed;
use aerie_lowering::lower::request::{Body, KernelRequest, PlaneGroup};
use aerie_lowering::lower::unit_meta::SlotRole;
use aerie_replay::Target;
use aether_contract::json::Json;
use codec::json::{parse, J};

/// The members every unit's description states, whatever its kernel.
const EVERY_UNIT: [&str; 16] = [
    "kernel",
    "precision",
    "exec_access",
    "digest",
    "params",
    "mutables",
    "arg_widths",
    "arg_shapes",
    "arg_dtypes",
    "slot_shapes",
    "zeroed_outputs",
    "dispatch",
    "planes_written",
    "buffers",
    "launch",
    "slots",
];

fn description_of(unit: &aerie_lowering::lower::request::UnitAnswer) -> J {
    parse(unit.description.as_ref().expect("a description")).expect("it is JSON")
}

fn keys(object: &J) -> Vec<&str> {
    object.obj().iter().map(|(k, _)| &**k).collect()
}

/// Oracle: the slot table of the unit's meta. Each per-slot member names exactly the slots its rule covers: the dtypes and
/// shapes every slot, the widths the per-sample planes, the shapes those and the planes of a run-time length.
#[test]
fn every_unit_of_the_fixture_states_its_slot_tables_for_every_slot_its_rule_covers() {
    for call in typed::calls() {
        let answer = typed::lowered(&call, false);
        for unit in &answer.units {
            let description = description_of(unit);
            let at = |m: &str| {
                description
                    .get(m)
                    .unwrap_or_else(|| panic!("{}: {} states no {m}", call.name, unit.meta.name))
            };
            for member in EVERY_UNIT {
                at(member);
            }
            // the made slots of a held plane are the door's: the description states them apart from the table a caller binds
            let held: Vec<&str> = description.get("held_slots").map_or_else(Vec::new, |list| {
                list.arr().iter().filter_map(|n| n.str()).collect()
            });
            let slots: Vec<_> = unit
                .meta
                .body
                .slots
                .iter()
                .filter(|s| !held.contains(&s.name.as_str()))
                .collect();
            // a plane a unit both reads and writes has two slots of one name and one entry
            let mut every: Vec<&str> = slots.iter().map(|s| s.name.as_str()).collect();
            every.sort_unstable();
            every.dedup();
            let mut dtypes = keys(at("arg_dtypes"));
            dtypes.sort_unstable();
            assert_eq!(dtypes, every, "{}", call.name);
            assert_eq!(keys(at("slot_shapes")).len(), keys(at("arg_dtypes")).len());
            for slot in slots.iter().copied() {
                let shape = at("slot_shapes").get(&slot.name).unwrap().arr().len();
                assert_eq!(shape, slot.shape.len(), "{}: {}", call.name, slot.name);
            }
            assert!(keys(at("arg_widths"))
                .iter()
                .all(|n| at("arg_shapes").get(n).is_some()));
            let mutables = at("mutables").arr().len();
            let written = slots
                .iter()
                .filter(|s| {
                    matches!(
                        s.role,
                        aerie_lowering::lower::unit_meta::SlotRole::Mutable
                            | aerie_lowering::lower::unit_meta::SlotRole::Out
                    )
                })
                .count();
            assert_eq!(mutables, written, "{}", call.name);
        }
    }
}

/// The call `name` of the fixture as the host library is asked for it.
fn host_request(name: &str) -> (typed::Call, KernelRequest) {
    let call = typed::calls().into_iter().find(|c| c.name == name).unwrap();
    let request = typed::request_for(&call, Target::Host, false);
    (call, request)
}

/// Oracle: the facts written into the request. A declared plane's notes and group and a run-stored plane come back
/// in the description under the members a binder reads, and a unit that binds them states them.
#[test]
fn the_plane_facts_and_run_stores_the_request_states_are_the_descriptions() {
    let (call, mut request) = host_request("mix_auto_host");
    let Body::Plain(member) = &mut request.body else {
        panic!("a plain body")
    };
    let [first, second] = &mut member.declared[..] else {
        panic!("two declared slots")
    };
    first.facts.sorted = true;
    first.tag = Some("index".into());
    first.facts.notes = vec![("unit".into(), "m".into())];
    first.facts.group = Some(PlaneGroup {
        parameter: "state".into(),
        field: "done".into(),
        form: "Record".into(),
    });
    second.facts.group = Some(PlaneGroup {
        parameter: "state".into(),
        field: "mix".into(),
        form: "Record".into(),
    });
    let (first, second) = (first.name.clone(), second.name.clone());
    request.run_stores = vec!["y".into()];
    let answer = typed::run(&call, &request).unwrap();
    let unit = answer
        .units
        .iter()
        .find(|u| u.meta.body.slots.iter().any(|s| s.name == first))
        .expect("a unit binds the first declared plane");
    let description = description_of(unit);
    let text = |path: &[&str]| {
        let mut at = &description;
        for step in path {
            at = at.get(step).unwrap_or_else(|| panic!("no {path:?}"));
        }
        at.str().map(str::to_string)
    };
    assert_eq!(
        description.get("sorted_inputs").map(|l| l.arr().len()),
        Some(1)
    );
    assert_eq!(text(&["plane_meta", &first, "unit"]), Some("m".into()));
    assert_eq!(text(&["records", "state", "done"]), Some(first.clone()));
    assert_eq!(text(&["records", "state", "mix"]), Some(second.clone()));
    assert!(unit.meta.body.slots.iter().any(|s| s.name == "y"));
    let stored = description.get("run_stores").expect("run_stores");
    assert_eq!(
        stored.arr().iter().filter_map(J::str).collect::<Vec<_>>(),
        ["y"]
    );
}

/// Oracle: the unit's own slot table and the axes it states for the slot. A shared parameter's natural shape is the slot's shape
/// followed by the extents of its plane's axes, whether or not the request declares the plane.
#[test]
fn a_shared_parameter_states_its_natural_shape_from_the_planes_axes() {
    let mut shared = 0;
    for call in typed::calls() {
        let request = typed::request_for(&call, Target::Host, false);
        let Ok(answer) = typed::run(&call, &request) else {
            continue;
        };
        let read = answer.units.iter().find_map(|unit| {
            let meta = &unit.meta;
            meta.launch.plane_axes.iter().find_map(|axes| {
                let slot = meta.body.slots.get(axes.slot)?;
                let input = matches!(slot.role, SlotRole::Lookup | SlotRole::PlaneIn);
                let fixed = axes.extents.iter().all(|e| *e > 0);
                let mut natural = slot.shape.clone();
                natural.extend(&axes.extents);
                (input && fixed).then(|| (slot.name.clone(), natural))
            })
        });
        let Some((plane, natural)) = read else {
            continue;
        };
        let mut asked = request.clone();
        asked.shared = vec![plane.clone()];
        let Ok(answer) = typed::run(&call, &asked) else {
            continue;
        };
        let stated = answer.units.iter().find_map(|unit| {
            let shapes = description_of(unit)
                .get("param_shapes")?
                .get(&plane)?
                .clone();
            Some(shapes.arr().iter().map(J::int).collect::<Vec<_>>())
        });
        assert_eq!(stated, Some(natural), "{}: {plane}", call.name);
        shared += 1;
    }
    assert!(
        shared > 0,
        "no call of the fixture reads a plane with fixed axes"
    );
}

/// The reason the host library gives for the call `name` with the member `member` of its first declared slot set to `value`.
fn refused_slot_member(name: &str, member: &str, value: &str) -> String {
    let call = typed::calls().into_iter().find(|c| c.name == name).unwrap();
    let value = aether_contract::json::Contract::parse(value).unwrap().0;
    let set = |members: &mut Vec<(String, Json)>| {
        let (_, body) = members.iter_mut().find(|(n, _)| n == "body").unwrap();
        let Json::Obj(kinds) = body else { panic!() };
        let Json::Obj(plain) = &mut kinds[0].1 else {
            panic!()
        };
        let (_, declared) = plain.iter_mut().find(|(n, _)| n == "declared").unwrap();
        let Json::Arr(slots) = declared else { panic!() };
        let Json::Obj(slot) = &mut slots[0] else {
            panic!()
        };
        slot.push((member.to_string(), value.clone()));
    };
    typed::lowered_after(&call, &set).expect_err("refused")
}

#[test]
fn a_malformed_plane_fact_is_refused_naming_the_slot_and_the_member() {
    let cases = [
        ("sorted", "1", "slot \"terminated\" sorted"),
        ("notes", "[]", "slot \"terminated\" notes"),
        ("notes", r#"{"a": 1}"#, "slot \"terminated\" notes"),
        (
            "group",
            r#"{"parameter": "p", "field": "f"}"#,
            "\"form\" is missing",
        ),
        (
            "group",
            r#"{"parameter": "p", "field": "f", "form": "Bag"}"#,
            "\"Bag\" is not one of",
        ),
    ];
    for (member, value, words) in cases {
        let why = refused_slot_member("event_untimed_host", member, value);
        assert!(why.contains(words), "{member} = {value}: {why}");
    }
}

#[test]
fn run_stores_that_are_not_sorted_names_each_once_are_refused_by_name() {
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "event_untimed_host")
        .unwrap();
    for value in [r#"["y", "x"]"#, r#"["y", "y"]"#, "[1]", r#""y""#] {
        let value = aether_contract::json::Contract::parse(value).unwrap().0;
        let set = |members: &mut Vec<(String, Json)>| {
            members.push(("run_stores".into(), value.clone()));
        };
        let why = typed::lowered_after(&call, &set).expect_err("refused");
        assert!(why.contains("run_stores"), "{why}");
    }
}

/// Oracle: the cost model's own counts in the unit's meta. Every auto group of the description lists its branches with every
/// count the meta holds, and a kernel with arithmetic states a non-zero count of it.
#[test]
fn an_auto_group_states_every_count_of_each_branch_it_costs() {
    let counts = |c: &aerie_lowering::lower::unit_meta::BranchCost| {
        [
            ("arith32", c.arith32),
            ("arith64", c.arith64),
            ("special32", c.special32),
            ("special64", c.special64),
            ("loads", c.loads),
            ("gathers", c.gathers),
            ("chain32", c.chain32),
            ("chain64", c.chain64),
            ("chain_special32", c.chain_special32),
            ("chain_special64", c.chain_special64),
        ]
    };
    let mut arithmetic = 0.0;
    for call in typed::calls() {
        let answer = typed::lowered(&call, false);
        for unit in &answer.units {
            let description = description_of(unit);
            for group in description.get("dispatch").unwrap().arr() {
                let Some(cost) = group.get("cost") else {
                    continue;
                };
                let stated = cost.get("branches").unwrap().arr();
                let meta = unit
                    .meta
                    .body
                    .dispatches
                    .iter()
                    .find(|d| d.name == group.get("name").unwrap().str().unwrap())
                    .unwrap();
                assert_eq!(stated.len(), meta.branch_costs.len(), "{}", call.name);
                for (branch, cost) in stated.iter().zip(&meta.branch_costs) {
                    for (member, count) in counts(cost) {
                        let found = branch
                            .get(member)
                            .unwrap_or_else(|| panic!("{}: no {member}", call.name));
                        assert!(
                            matches!(found, J::Num(n) if n.to_bits() == count.to_bits()),
                            "{}: {member} is {found:?}, not {count}",
                            call.name
                        );
                    }
                    arithmetic += cost.arith32 + cost.arith64;
                }
            }
        }
    }
    assert!(
        arithmetic > 0.0,
        "no auto group of the fixture has arithmetic"
    );
}

/// Oracle: the description of the stage's own unit, from the same answer. A cut kernel's first stage lists every stage with that
/// stage unit's description, and a listed description lists no stages itself.
#[test]
fn every_stage_of_a_cut_kernel_carries_its_units_own_description_and_cells() {
    let mut cut = 0;
    for call in typed::calls() {
        let answer = typed::lowered(&call, false);
        for unit in &answer.units {
            let description = description_of(unit);
            let Some(stages) = description.get("stages") else {
                continue;
            };
            cut += 1;
            for stage in stages.arr() {
                let name = stage.get("kernel").unwrap().str().unwrap();
                let own = stage
                    .get("description")
                    .unwrap_or_else(|| panic!("{}: stage {name}", call.name));
                assert_eq!(own.get("kernel").and_then(J::str), Some(name));
                assert!(own.get("stages").is_none(), "{}: {name}", call.name);
                // the cells a stage's own description states are those of the unit's description
                let top = answer
                    .units
                    .iter()
                    .find(|u| u.meta.name == name)
                    .map(description_of);
                let cells = |d: &J| format!("{:?}", d.get("cells"));
                assert_eq!(cells(own), cells(&top.unwrap()), "{}: {name}", call.name);
            }
        }
    }
    assert!(cut > 0, "no kernel of the fixture is cut into stages");
}

/// Oracle: the description of the unit that lists the stages. The description a stage nests is that unit's own description
/// without the listing, so the two state the same members but for `stages`, which a description cannot contain itself.
#[test]
fn the_description_a_stage_nests_states_every_member_of_a_built_one_but_stages() {
    let mut cut = 0;
    for call in typed::calls() {
        let answer = typed::lowered(&call, false);
        for unit in &answer.units {
            let description = description_of(unit);
            let Some(stages) = description.get("stages") else {
                continue;
            };
            let first = &stages.arr()[0];
            if first.get("kernel").and_then(J::str) != Some(unit.meta.name.as_str()) {
                continue;
            }
            cut += 1;
            let nested = first.get("description").unwrap();
            let mut listed = keys(&description);
            listed.retain(|m| *m != "stages");
            let mut own = keys(nested);
            listed.sort_unstable();
            own.sort_unstable();
            assert_eq!(own, listed, "{}: {}", call.name, unit.meta.name);
        }
    }
    assert!(cut > 0, "no kernel of the fixture lists itself as a stage");
}

/// Oracle: the declared type. A plane a front end declares with its whole type (the payload shape followed by its axes' extents,
/// no `axes`) has every stated axis as payload, so any compact array of its elements binds and the description does not list it.
#[test]
fn a_sink_plane_declared_with_its_whole_type_is_not_listed_among_the_planes_with_axes() {
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "sum_of_outer_host")
        .unwrap();
    let whole = r#"{"dtype": "F64", "name": "out", "role": "PlaneOut", "shape": [71, 71]}"#;
    let declare = |members: &mut Vec<(String, Json)>| {
        let (_, body) = members.iter_mut().find(|(n, _)| n == "body").unwrap();
        let Json::Obj(kinds) = body else { panic!() };
        let Json::Obj(plain) = &mut kinds[0].1 else {
            panic!()
        };
        let slot = aether_contract::json::Contract::parse(whole).unwrap().0;
        match plain.iter_mut().find(|(n, _)| n == "declared") {
            Some((_, Json::Arr(slots))) => slots.push(slot),
            _ => plain.push(("declared".into(), Json::Arr(vec![slot]))),
        }
    };
    let answer = typed::lowered_after(&call, &declare).expect("the whole type is accepted");
    let listed = answer.units.iter().any(|unit| {
        description_of(unit)
            .get("plane_axes")
            .is_some_and(|axes| axes.get("out").is_some())
    });
    assert!(!listed);
}

/// Lowers the call `name` with the top-level member `index_width` set to `width` (a JSON number or text) and a plane of `extent`
/// elements declared when `extent` is given.
fn lowered_with_index_width(
    name: &str,
    width: &str,
    extent: Option<i64>,
) -> Result<aerie_lowering::lower::request::KernelAnswer, String> {
    let call = typed::calls().into_iter().find(|c| c.name == name).unwrap();
    let width = aether_contract::json::Contract::parse(width).unwrap().0;
    let state = |members: &mut Vec<(String, Json)>| {
        members.push(("index_width".into(), width.clone()));
        let Some(extent) = extent else { return };
        let (_, body) = members.iter_mut().find(|(n, _)| n == "body").unwrap();
        let Json::Obj(kinds) = body else { panic!() };
        let Json::Obj(plain) = &mut kinds[0].1 else {
            panic!()
        };
        let slot =
            format!(r#"{{"dtype": "F64", "name": "wide", "role": "Lookup", "shape": [{extent}]}}"#);
        let slot = aether_contract::json::Contract::parse(&slot).unwrap().0;
        match plain.iter_mut().find(|(n, _)| n == "declared") {
            Some((_, Json::Arr(slots))) => slots.push(slot),
            _ => plain.push(("declared".into(), Json::Arr(vec![slot]))),
        }
    };
    typed::lowered_after(&call, &state)
}

/// Oracle: the width the request states. A kernel that states `index_width` 64 has every unit state `address_bytes` 8 in its record
/// and its description whatever its extents; one that does not state it keeps 4 for these small extents.
#[test]
fn a_kernel_that_states_the_index_width_64_states_address_bytes_8_in_every_unit() {
    for (width, bytes) in [("64", 8), ("32", 4)] {
        let answer = lowered_with_index_width("scaled_sum_host", width, None).unwrap();
        assert_ne!(answer.units.len(), 0);
        for unit in &answer.units {
            assert_eq!(unit.meta.address_bytes, bytes, "{width}");
            let stated = description_of(unit).get("address_bytes").map(J::int);
            assert_eq!(stated, Some(i64::from(bytes)), "{width}");
        }
    }
}

/// Oracle: the sample count's slot is the unit's address type, named by the door's header: an 8-byte unit states it as the
/// unsigned 64-bit element type and a 4-byte unit as the unsigned 32-bit one, in every unit of every kernel that binds one.
#[test]
fn the_sample_count_slot_is_the_unsigned_integer_of_the_units_address_width() {
    for (width, bytes, wire) in [("64", 8, "EG_DTYPE_UINT64"), ("32", 4, "EG_DTYPE_UINT32")] {
        let mut counts = 0;
        for call in typed::calls() {
            let Ok(answer) = lowered_with_index_width(&call.name, width, None) else {
                continue;
            };
            for unit in &answer.units {
                assert_eq!(unit.meta.address_bytes, bytes, "{width}");
                for slot in &unit.meta.body.slots {
                    if slot.role == SlotRole::Nsamples {
                        assert_eq!(slot.dtype.c_name(), wire, "{width} {}", call.name);
                        counts += 1;
                    }
                }
            }
        }
        assert_ne!(counts, 0, "{width}: no kernel binds a sample count");
    }
}

/// Oracle: the refusals by name. A width of 32 over a plane whose count needs 64 bits names the plane, and any other value names
/// the two widths.
#[test]
fn an_index_width_the_extents_or_the_values_refuse_is_refused_by_name() {
    let why = lowered_with_index_width("scaled_sum_host", "32", Some(4_294_967_296)).unwrap_err();
    assert!(
        why.contains("index_width") && why.contains("plane wide"),
        "{why}"
    );
    // an integer that is no width is refused naming the widths of the integer table's index rows
    for other in ["16", "0", "-64"] {
        let why = lowered_with_index_width("scaled_sum_host", other, None).unwrap_err();
        assert!(
            why.contains("index_width") && why.contains("32, 64"),
            "{other}: {why}"
        );
    }
    for other in ["\"64\"", "64.5"] {
        let why = lowered_with_index_width("scaled_sum_host", other, None).unwrap_err();
        assert!(
            why.contains("index_width") && why.contains("not an integer"),
            "{other}: {why}"
        );
    }
    let wide = lowered_with_index_width("scaled_sum_host", "64", Some(4_294_967_296)).unwrap();
    assert!(wide.units.iter().all(|u| u.meta.address_bytes == 8));
}

/// The reason the host library gives for `event_untimed_host` with its declared slots replaced by `declared` (a JSON list of
/// slots) and `run_stores` stated when given, or none when it lowers.
fn declared_refusal(declared: &str, run_stores: Option<&str>) -> Option<String> {
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "event_untimed_host")
        .unwrap();
    let parse = |text: &str| aether_contract::json::Contract::parse(text).unwrap().0;
    let (declared, run_stores) = (parse(declared), run_stores.map(parse));
    let set = |members: &mut Vec<(String, Json)>| {
        let (_, body) = members.iter_mut().find(|(n, _)| n == "body").unwrap();
        let Json::Obj(kinds) = body else { panic!() };
        let Json::Obj(plain) = &mut kinds[0].1 else {
            panic!()
        };
        let (_, held) = plain.iter_mut().find(|(n, _)| n == "declared").unwrap();
        *held = declared.clone();
        if let Some(stores) = &run_stores {
            members.push(("run_stores".into(), stores.clone()));
        }
    };
    typed::lowered_after(&call, &set).err()
}

/// One declared slot of `event_untimed_host`'s planes, with the extra members `extra` (a JSON member list, or empty).
fn plane(role: &str, name: &str, extra: &str) -> String {
    let more = if extra.is_empty() {
        String::new()
    } else {
        format!(",{extra}")
    };
    format!(r#"{{"role":"{role}","name":"{name}","dtype":"F64","shape":[]{more}}}"#)
}

#[test]
fn a_sorted_plane_that_is_not_an_index_input_is_refused_by_name() {
    let why = declared_refusal(
        &format!("[{}]", plane("PlaneIn", "dt", r#""sorted":true"#)),
        None,
    )
    .expect("refused");
    assert!(why.contains("slot \"dt\" sorted"), "{why}");
    let index = plane("PlaneIn", "dt", r#""sorted":true,"tag":"index""#);
    assert_eq!(declared_refusal(&format!("[{index}]"), None), None);
}

#[test]
fn a_slot_stated_twice_is_refused_and_an_in_and_out_plane_is_two_roles_of_one_name() {
    let twice = format!("[{0},{0}]", plane("PlaneIn", "dt", ""));
    let why = declared_refusal(&twice, None).expect("refused");
    assert!(why.contains("\"dt\"") && why.contains("twice"), "{why}");
    let both = format!(
        "[{},{}]",
        plane("PlaneIn", "dt", r#""sorted":true,"tag":"index""#),
        plane("PlaneOut", "dt", r#""sorted":true,"tag":"index""#)
    );
    assert_eq!(declared_refusal(&both, None), None);
}

#[test]
fn a_group_that_contradicts_itself_is_refused_by_name() {
    let group = |parameter: &str, field: &str, form: &str| {
        format!(r#""group":{{"parameter":"{parameter}","field":"{field}","form":"{form}"}}"#)
    };
    let cases = [
        (
            [group("p", "a", "Record"), group("p", "b", "Rows")],
            "parameter \"p\" is stated as both Record and Rows",
        ),
        (
            [group("p", "a", "Record"), group("p", "a", "Record")],
            "field \"a\" of parameter \"p\" is stated twice",
        ),
        (
            [group("", "a", "Record"), group("q", "a", "Record")],
            "names no parameter",
        ),
        (
            [group("p", "", "Record"), group("q", "a", "Record")],
            "names no field",
        ),
    ];
    for (groups, words) in cases {
        let slots = format!(
            "[{},{}]",
            plane("PlaneIn", "dt", &groups[0]),
            plane("PlaneOut", "y", &groups[1])
        );
        let why = declared_refusal(&slots, None).unwrap_or_else(|| panic!("{words}: lowered"));
        assert!(why.contains(words), "{words}: {why}");
    }
}

/// The answer of the host library for `event_untimed_host` with the request member `refine` stated as `refine` (a JSON text).
fn refine_lowered(refine: &str) -> Result<aerie_lowering::lower::request::KernelAnswer, String> {
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "event_untimed_host")
        .unwrap();
    let refine = aether_contract::json::Contract::parse(refine).unwrap().0;
    typed::lowered_after(&call, &|members: &mut Vec<(String, Json)>| {
        members.push(("refine".into(), refine.clone()));
    })
}

/// Oracle: the names written into the request, and the same kernel lowered without them. The planes of the refine entry are named
/// by the request, not declared as slots, so the description states them and the units bind the slots they bind without them.
#[test]
fn the_refine_planes_the_request_names_are_described_and_bind_no_slot() {
    let named = r#"{"time":"t","step":"dt","t0":"t_0","tau":"dt_tau"}"#;
    let answer = refine_lowered(named).unwrap_or_else(|why| panic!("{why}"));
    let call = typed::calls()
        .into_iter()
        .find(|c| c.name == "event_untimed_host")
        .unwrap();
    let without = typed::lowered_after(&call, &|_| {});
    let slots_of = |answer: &aerie_lowering::lower::request::KernelAnswer| {
        let slots = answer.units.iter().flat_map(|u| u.meta.body.slots.iter());
        slots.map(|s| s.name.clone()).collect::<Vec<_>>()
    };
    assert_eq!(slots_of(&answer), slots_of(&without.unwrap()));
    for unit in &answer.units {
        let description = description_of(unit);
        let at = |member: &str, key: &str| {
            description
                .get(member)
                .and_then(|m| m.get(key))
                .and_then(J::str)
                .map(str::to_string)
        };
        assert_eq!(at("refine_planes", "t0").as_deref(), Some("t_0"));
        assert_eq!(at("refine_planes", "tau").as_deref(), Some("dt_tau"));
        assert_eq!(at("time_planes", "plane").as_deref(), Some("t"));
        assert_eq!(at("time_planes", "step").as_deref(), Some("dt"));
    }
    for (hostile, words) in [
        (
            r#"{"time":"t","step":"dt","t0":"t_0"}"#,
            "\"tau\" is missing",
        ),
        (
            r#"{"time":"t","step":"dt","t0":"t_0","tau":""}"#,
            "refine tau",
        ),
        (
            r#"{"time":"t","step":"dt","t0":"t_0","tau":"x","h":"y"}"#,
            "\"h\"",
        ),
    ] {
        let why = refine_lowered(hostile).expect_err(hostile);
        assert!(why.contains(words), "{hostile}: {why}");
    }
}

#[test]
fn a_run_store_that_is_empty_or_no_plane_of_the_request_is_refused_by_name() {
    for (stores, words) in [
        (r#"[""]"#, "run_stores names no plane"),
        (
            r#"["ghost"]"#,
            "run_stores names \"ghost\", which is no plane",
        ),
    ] {
        let why =
            declared_refusal("[]", Some(stores)).unwrap_or_else(|| panic!("{stores}: lowered"));
        assert!(why.contains(words), "{stores}: {why}");
    }
    assert_eq!(declared_refusal("[]", Some(r#"["y"]"#)), None);
}

#[test]
fn a_run_store_the_kernel_binds_without_listing_or_declaring_it_is_kept() {
    // the first call of the fixture whose kernel writes a plane its request neither lists nor declares
    let (call, request, unlisted) = typed::calls()
        .into_iter()
        .find_map(|call| {
            let request = typed::request_for(&call, Target::Host, false);
            let Body::Plain(member) = &request.body else {
                return None;
            };
            let answer = typed::run(&call, &request).ok()?;
            let unlisted = answer
                .units
                .iter()
                .flat_map(|u| &u.meta.body.slots)
                .find(|s| {
                    s.role == SlotRole::PlaneOut
                        && !request.planes.contains(&s.name)
                        && !member.declared.iter().any(|d| d.name == s.name)
                })?
                .name
                .clone();
            Some((call, request, unlisted))
        })
        .expect("a written plane a request neither lists nor declares");
    let mut stored = request.clone();
    stored.run_stores = vec![unlisted.clone()];
    let answer = typed::run(&call, &stored).unwrap_or_else(|why| panic!("{unlisted}: {why}"));
    let binder = answer
        .units
        .iter()
        .find(|u| u.meta.body.slots.iter().any(|s| s.name == unlisted))
        .unwrap();
    let description = description_of(binder);
    let kept = description.get("run_stores").map(|l| l.arr().len());
    assert_eq!(kept, Some(1), "{unlisted}");
}
