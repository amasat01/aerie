//! A value above the fold threshold that nothing writes straight lives in a per-sample plane the lowering records: a whole unit, a
//! cut unit, a two-path unit and a stage that runs once each record `hd0` with the lookup slot that reads it. Oracle: the product
//! of two 33 x 33 matrices read twice by the next product is 1089 elements, which no local of a stage may hold, written by hand.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod common;
mod merge_input;
mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_lowering::lower::unit_meta::Wire;
use aerie_lowering::lower::unit_meta::{PlaneUnit, SlotRole, WireDtype};
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};
use std::fmt::Write;

/// The text of the nodes of a kernel, from the lines of its nodes and the sinks it names.
fn dump(nodes: &[&str], root: &[usize]) -> String {
    let mut text = String::from("raptor.ir.dump/3\n");
    for node in nodes {
        writeln!(text, "n|{node}").unwrap();
    }
    for sink in root {
        writeln!(text, "root|#{sink}").unwrap();
    }
    text
}

/// The leaf of the per-sample input `a`, a 33 x 33 matrix.
const A: &str = "Leaf|f64|(33, 33)|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'a'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))";

/// A product of two operands, `n x n`.
fn product(a: usize, b: usize) -> String {
    format!("Op|f64|(33, 33)|None|(#{a}, #{b})|(('kind', 'mm'), ('literal', None))")
}

/// The request of a kernel named `name` over the sinks `sinks` and the planes `planes`, with the members `extra` beside them.
fn call(
    name: &str,
    nodes: &[String],
    sinks: &[usize],
    (planes, extra): (&str, &str),
) -> typed::Call {
    let nodes: Vec<&str> = nodes.iter().map(String::as_str).collect();
    let list: Vec<String> = sinks.iter().map(ToString::to_string).collect();
    let member = format!(
        r#"{{"declared": [], "exempt": ["fused_steps"], "name": "{name}", "sinks": [{}]}}"#,
        list.join(", ")
    );
    let step = if extra.is_empty() {
        String::new()
    } else {
        format!(r#""one_step": {member}, "steps": "auto", "steps_max": 64, "#)
    };
    let steps = if extra.is_empty() {
        r#""steps": 1, "#
    } else {
        ""
    };
    let request = format!(
        r#"{{"body": {{"Plain": {member}}}, "exports_block": false, "kind": {{"active_set": false, "guard": "Default", "samples": null, "sink": "Plain"}}, "sample_space": [{{}}], "name": "{name}", "planes": [{planes}], {step}{steps}"precision": "Float64", "target": "host"}}"#
    );
    typed::stated(
        name,
        Contract::parse(&request).expect("a request").0,
        dump(&nodes, sinks),
    )
}

/// A store of the value `value` into the mutable plane `out`.
fn store(value: usize) -> String {
    store_to("out", value)
}

/// A store of the value `value` into the mutable plane `name`.
fn store_to(name: &str, value: usize) -> String {
    format!(
        "Assign|f64|(33, 33)|None|(#{value},)|(('kind', 'assign'), ('role', 'mutable'), ('name', '{name}'), ('axes', ()))"
    )
}

/// The lowering of the call for the host.
fn lowered(call: &typed::Call) -> KernelAnswer {
    let request = typed::request_for(call, Target::Host, false);
    typed::run(call, &request).expect("the kernel lowers")
}

/// What the answer records of the plane `hd0`: its unit and size, and whether some unit of the answer reads it through exactly one
/// slot of that name, a lookup (the unit that lists the stages of a cut kernel holds the plane, the stage that reads it the slot).
fn held(answer: &KernelAnswer) -> Vec<(PlaneUnit, i64, bool)> {
    let mut found: Vec<(PlaneUnit, i64, bool)> = vec![];
    for unit in &answer.units {
        for plane in unit
            .meta
            .body
            .team_planes
            .iter()
            .filter(|p| p.name == "hd0")
        {
            assert_eq!(plane.dtype, WireDtype::Real);
            // the slot is declared with the plane's slice as its shape
            let lookup = answer.units.iter().any(|u| {
                let named: Vec<_> = u
                    .meta
                    .body
                    .slots
                    .iter()
                    .filter(|s| s.name == "hd0")
                    .collect();
                named.len() == 1
                    && named[0].role == SlotRole::Lookup
                    && named[0].shape == [plane.size]
            });
            found.push((plane.unit, plane.size, lookup));
        }
    }
    found
}

#[test]
fn a_whole_unit_records_the_plane_of_a_product_it_reads_twice_and_its_lookup_slot() {
    let nodes = [A.into(), product(0, 0), product(1, 1), store(2)];
    let answer = lowered(&call("whole", &nodes, &[3], ("\"a\", \"out\"", "")));
    assert_eq!(held(&answer), [(PlaneUnit::Sample, 1089, true)]);
}

#[test]
fn a_cut_unit_records_the_plane_in_its_stage_and_its_lookup_slot() {
    let first = "Op|f64|()|None|(#2,)|(('kind', 'component'), ('literal', (0, 0)))";
    let total = "ReduceSamples|f64|()|None|(#3,)|(('op', 'sum'), ('key', None), ('count', None), ('contract', 'auto'), ('kept', ()), ('grid', ()))";
    let scaled = "Op|f64|(33, 33)|None|(#2, #4)|(('kind', 'mul'), ('literal', None))";
    let nodes = [
        A.into(),
        product(0, 0),
        product(1, 1),
        first.into(),
        total.into(),
        scaled.into(),
        store(5),
    ];
    let answer = lowered(&call("cut", &nodes, &[6], ("\"a\", \"out\"", "")));
    assert!(answer.units.len() > 1, "a kernel cut into stages");
    assert_eq!(held(&answer), [(PlaneUnit::Sample, 1089, true)]);
}

#[test]
fn a_two_path_unit_records_the_plane_once_for_both_paths() {
    let nodes = [A.into(), product(0, 0), product(1, 1), store(2)];
    let answer = lowered(&call("pair", &nodes, &[3], ("\"a\", \"out\"", "step")));
    let found = held(&answer);
    assert_eq!(
        found.first(),
        Some(&(PlaneUnit::Sample, 1089, true)),
        "{found:?}"
    );
}

#[test]
fn a_stage_that_runs_once_records_a_plane_of_the_run() {
    let x = "Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))";
    let total = "ReduceSamples|f64|()|None|(#0,)|(('op', 'sum'), ('key', None), ('count', None), ('contract', 'auto'), ('kept', ()), ('grid', ()))";
    let ones = vec!["#1"; 33].join(", ");
    let column = format!("Op|f64|(33,)|None|({ones})|(('kind', 'vec'), ('literal', None))");
    let outer = "Op|f64|(33, 33)|None|(#2, #2)|(('kind', 'outer'), ('literal', None))";
    let first = "Op|f64|()|None|(#5,)|(('kind', 'component'), ('literal', (0, 0)))";
    let zero = "Const|i32|()|None|()|(('literal', 0),)";
    let update = "Update|f64|()|None|(#6, #7)|(('kind', 'update'), ('name', 'f'), ('role', 'plane_out'), ('op', 'store'), ('edge', 'unchecked'))";
    let nodes = [
        x.into(),
        total.into(),
        column,
        outer.into(),
        product(3, 3),
        product(4, 4),
        first.into(),
        zero.into(),
        update.into(),
    ];
    let answer = lowered(&call("once", &nodes, &[8], ("\"x\", \"f\"", "")));
    assert_eq!(held(&answer), [(PlaneUnit::Once, 1089, true)]);
}

/// A kernel whose three branches of a dispatch each read the product of two 33 x 33 matrices twice, as the dispatch `class` makes
/// the branches units of a group.
fn dispatched(class: &str) -> typed::Call {
    let k = "Leaf|int32|()|'index'|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))";
    let cast = "Op|i32|()|None|(#0,)|(('kind', 'cast'), ('literal', 'i32'))";
    let first =
        |of: usize| format!("Op|f64|()|None|(#{of},)|(('kind', 'component'), ('literal', (0, 0)))");
    let dispatch = format!("{class}|f64|()|None|(#1, #5, #7, #9)|()");
    let assign = "Assign|f64|()|None|(#10,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))";
    let nodes = [
        k.into(),
        cast.into(),
        A.into(),
        product(2, 2),
        product(3, 3),
        first(4),
        product(3, 2),
        first(6),
        product(2, 3),
        first(8),
        dispatch,
        assign.into(),
    ];
    call("branches", &nodes, &[11], ("\"k\", \"a\", \"y\"", ""))
}

/// A dispatch whose first branch holds the products of 33 x 33 matrices and whose second holds those of 20 x 20 matrices.
fn dispatched_unequally(class: &str) -> typed::Call {
    let k = "Leaf|int32|()|'index'|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))";
    let cast = "Op|i32|()|None|(#0,)|(('kind', 'cast'), ('literal', 'i32'))";
    let b = "Leaf|f64|(20, 20)|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'b'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))";
    let small = |x: usize, y: usize| {
        format!("Op|f64|(20, 20)|None|(#{x}, #{y})|(('kind', 'mm'), ('literal', None))")
    };
    let first =
        |of: usize| format!("Op|f64|()|None|(#{of},)|(('kind', 'component'), ('literal', (0, 0)))");
    let dispatch = format!("{class}|f64|()|None|(#1, #5, #9, #5)|()");
    let assign = "Assign|f64|()|None|(#10,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))";
    let nodes = [
        k.into(),
        cast.into(),
        A.into(),
        product(2, 2),
        product(3, 3),
        first(4),
        b.into(),
        small(6, 6),
        small(7, 7),
        first(8),
        dispatch,
        assign.into(),
    ];
    call("unequal", &nodes, &[11], ("\"k\", \"a\", \"b\", \"y\"", ""))
}

#[test]
fn the_branches_of_a_group_that_hold_matrices_of_different_sizes_each_declare_their_own_slice() {
    for class in ["AutoDispatch", "SegmentedDispatch"] {
        let answer = lowered(&dispatched_unequally(class));
        for unit in &answer.units {
            for plane in &unit.meta.body.team_planes {
                let slots: Vec<_> = unit
                    .meta
                    .body
                    .slots
                    .iter()
                    .filter(|s| s.name == plane.name)
                    .collect();
                assert_eq!(slots.len(), 1, "{class} {}: {}", unit.meta.name, plane.name);
                assert_eq!(
                    slots[0].shape,
                    [plane.size],
                    "{class} {}: {}",
                    unit.meta.name,
                    plane.name
                );
            }
        }
        let sizes: Vec<i64> = answer
            .units
            .iter()
            .flat_map(|u| u.meta.body.team_planes.iter().map(|p| p.size))
            .collect();
        assert!(
            sizes.contains(&1089) && sizes.contains(&400),
            "{class}: {sizes:?}"
        );
    }
}

#[test]
fn the_branch_units_of_a_dispatch_group_record_their_planes_and_lookup_slots() {
    for class in ["AutoDispatch", "SegmentedDispatch"] {
        let answer = lowered(&dispatched(class));
        let found = held(&answer);
        assert!(!found.is_empty(), "{class}: no held plane");
        assert!(found.iter().all(|f| f.2), "{class}: {found:?}");
    }
}

/// The merge of the host answer of `host` and the answer of `device` for a device of architecture `sm_75`, or its refusal.
fn merged(host: &typed::Call, device: &typed::Call) -> Result<KernelAnswer, String> {
    let run = |call: &typed::Call, target: Target| {
        let request = typed::request_for(call, target, true);
        typed::run_on(call, &request, Some("sm_75")).map(|answer| answer.to_json())
    };
    let answers = [run(device, Target::Device)?, run(host, Target::Host)?];
    let answers: Vec<&str> = answers.iter().map(String::as_str).collect();
    aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &answers))
        .map(|text| KernelAnswer::from_json(&text).expect("a merged answer"))
        .map_err(|why| why.reason)
}

#[test]
fn a_unit_the_host_holds_and_the_device_splits_merges_and_its_made_slots_are_no_caller_surface() {
    let call = typed::eigh_values_32();
    let both = merged(&call, &call).expect("the two targets merge");
    let unit = both
        .units
        .iter()
        .find(|u| u.meta.name == "la_eigh_values_32")
        .unwrap();
    let text = unit.description.clone().expect("a description");
    let description = Contract::parse(&text).unwrap().0;
    let slots: Vec<&str> = description
        .get("slots")
        .unwrap()
        .arr()
        .iter()
        .map(|s| s.str().unwrap())
        .collect();
    assert_eq!(slots, ["info", "w", "A"], "what a caller binds");
    assert!(
        text.contains("held_slots"),
        "a target states its made slots"
    );
}

#[test]
fn a_slot_a_caller_binds_that_differs_between_targets_is_still_refused() {
    let host = typed::eigh_values_32();
    let device = typed::renamed(&host, "A", "B");
    let why = merged(&host, &device).unwrap_err();
    assert!(
        why.contains("do not describe the unit \"la_eigh_values_32\" alike"),
        "{why}"
    );
}

#[test]
fn the_pieces_of_a_chain_record_the_planes_they_hold() {
    let out = "Leaf|f64|(33, 33)|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'out'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))";
    let nodes = [
        A.into(),
        product(0, 0),
        product(1, 1),
        store(2),
        out.into(),
        product(4, 4),
        product(5, 5),
        "Op|f64|()|None|(#6,)|(('kind', 'component'), ('literal', (0, 0)))".into(),
        "ReduceSamples|f64|()|None|(#7,)|(('op', 'sum'), ('key', None), ('count', None), ('contract', 'auto'), ('kept', ()), ('grid', ()))".into(),
        "Op|f64|(33, 33)|None|(#6, #8)|(('kind', 'mul'), ('literal', None))".into(),
        store_to("again", 9),
    ];
    let member = |sink: usize, name: &str| {
        format!(
            r#"{{"declared": [], "exempt": ["fused_steps"], "name": "{name}", "sinks": [{sink}]}}"#
        )
    };
    let request = format!(
        r#"{{"body": {{"Chain": [{}, {}]}}, "exports_block": false, "kind": {{"active_set": false, "guard": "Default", "samples": null, "sink": "Plain"}}, "sample_space": [{{}}], "name": "chain", "planes": ["a", "out", "again"], "precision": "Float64", "steps": 1, "target": "host"}}"#,
        member(3, "first"),
        member(10, "second")
    );
    let chain = typed::stated(
        "chain",
        Contract::parse(&request).expect("a request").0,
        dump(
            &nodes.iter().map(String::as_str).collect::<Vec<_>>(),
            &[3, 10],
        ),
    );
    let answer = lowered(&chain);
    assert!(
        answer.units.len() > 2,
        "the chain is cut: {}",
        answer.units.len()
    );
    let found = held(&answer);
    assert!(!found.is_empty() && found.iter().all(|f| f.2), "{found:?}");
}

#[test]
fn a_winner_plane_a_unit_reads_is_no_made_slot_of_a_held_plane() {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "keyed_store_reversed_host")
        .expect("a line of the fixture");
    for unit in &typed::lowered(&call, false).units {
        let text = unit.description.clone().expect("a description");
        assert!(!text.contains("held_slots"), "{}", unit.meta.name);
    }
}

/// The kernel of the first row of this file, a whole unit that holds a 33 x 33 product it reads twice.
fn whole_call() -> typed::Call {
    let nodes = [A.into(), product(0, 0), product(1, 1), store(2)];
    call("whole", &nodes, &[3], ("\"a\", \"out\"", ""))
}

/// The lowering of the whole kernel by the plain-C library, or none when the machine has no C compiler.
fn embedded_answer() -> Option<KernelAnswer> {
    let thread = std::thread::current();
    let root = std::env::temp_dir().join(format!(
        "aerie_held_embedded_{}_{}",
        std::process::id(),
        thread.name().unwrap_or("test")
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let machine = common::c_machine(&root);
    std::fs::remove_dir_all(&root).unwrap();
    let state = Contract::parse(&machine?).unwrap().0;
    Some(typed::run_embedded(&whole_call(), &state).expect("the C library lowers the kernel"))
}

#[test]
fn the_plain_c_library_holds_nothing_as_it_has_no_runtime_to_make_the_planes() {
    let Some(answer) = embedded_answer() else {
        return common::skipped(None, "the machine has no C compiler");
    };
    assert_eq!(held(&answer), []);
    assert!(
        answer
            .units
            .iter()
            .all(|u| u.meta.body.slots.iter().all(|s| s.name != "hd0")),
        "no slot reads a plane the library does not make"
    );
}

#[test]
fn a_build_of_the_host_and_the_c_library_keeps_the_plan_of_each() {
    let Some(embedded) = embedded_answer() else {
        return common::skipped(None, "the machine has no C compiler");
    };
    let host = lowered(&whole_call());
    assert_eq!(held(&host), [(PlaneUnit::Sample, 1089, true)]);
    let answers = [host.to_json(), embedded.to_json()];
    let answers: Vec<&str> = answers.iter().map(String::as_str).collect();
    let merged =
        aerie_lowering::lower::merge(&merge_input::input(&["host", "embedded-c"], &answers))
            .unwrap_or_else(|why| panic!("the two targets do not merge: {}", why.reason));
    let merged = KernelAnswer::from_json(&merged).expect("a merged answer");
    let description = merged.units[0].description.clone().expect("a description");
    let text = Contract::parse(&description).unwrap().0;
    let plan = |target: &str| {
        text.get("targets")
            .and_then(|t| t.get(target))
            .and_then(|t| t.get("plan"))
            .map(Json::to_text)
    };
    let host_plan = plan("host").expect("the host states its plan");
    assert!(host_plan.contains("held_slots"), "{host_plan}");
    assert!(
        plan("embedded-c").is_none_or(|p| !p.contains("held_slots")),
        "the C library states no held slot"
    );
}

#[test]
fn a_whole_unit_that_only_holds_records_its_planes_and_slots_and_no_stage() {
    let nodes = [A.into(), product(0, 0), product(1, 1), store(2)];
    let answer = lowered(&call("whole", &nodes, &[3], ("\"a\", \"out\"", "")));
    assert_eq!(answer.units.len(), 1, "a whole unit is not split");
    let meta = &answer.units[0].meta;
    assert!(meta.stages.is_empty(), "a unit that only holds is no stage");
    assert!(meta.body.cells.is_empty(), "it stores no cell");
    let planes: Vec<_> = meta
        .body
        .team_planes
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(planes, ["hd0", "hd1"]);
    for plane in planes {
        let slots = meta.body.slots.iter().filter(|s| s.name == plane);
        assert_eq!(slots.count(), 1, "{plane} has its made slot");
    }
}

#[test]
fn a_whole_unit_that_is_placed_keeps_its_one_stage_block() {
    let answer = lowered(
        &typed::calls()
            .into_iter()
            .find(|c| c.name == "fill_mask_device")
            .unwrap(),
    );
    let meta = &answer.units[0].meta;
    assert_eq!(meta.stages.len(), 1);
}

/// A kernel a thread box can serve: its samples are two axes (a sample divided by 256) and it reads a table at the fast axis only,
/// so its lanes run along the slow axis. Each lane builds a vector of `n` entries from its own sample, an `n x n` outer product
/// of it and the square of the square of that.
fn boxable_call(n: usize) -> typed::Call {
    let t = |s: &str| s.to_string();
    let matrix = |kind: &str, a: usize, b: usize| {
        format!("Op|f64|({n}, {n})|None|(#{a}, #{b})|(('kind', '{kind}'), ('literal', None))")
    };
    let nodes: Vec<String> = vec![
        t("Leaf|f64|()|None|()|(('kind', 'table_read'), ('role', 'lookup'), ('name', 'tab'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))"),
        t("SampleIndex|i32|()|None|()|()"),
        t("Const|i32|()|None|()|(('literal', 256),)"),
        t("Op|i32|()|None|(#1, #2)|(('kind', 'div'), ('literal', None))"),
        t("Op|i32|()|None|(#3, #2)|(('kind', 'mul'), ('literal', None))"),
        t("Op|i32|()|None|(#1, #4)|(('kind', 'sub'), ('literal', None))"),
        t("At|f64|()|None|(#0, #5)|(('kind', 'at'), ('literal', None), ('edge', 'clamp'))"),
        t("Op|f64|()|None|(#3,)|(('kind', 'cast'), ('literal', 'f64'))"),
        t("Op|f64|()|None|(#6, #7)|(('kind', 'add'), ('literal', None))"),
        format!("Op|f64|({n},)|None|({})|(('kind', 'vec'), ('literal', None))", vec!["#8"; n].join(", ")),
        format!("Op|f64|({n}, {n})|None|(#9, #9)|(('kind', 'outer'), ('literal', None))"),
        matrix("mm", 10, 10),
        matrix("mm", 11, 11),
        t("Op|f64|()|None|(#12,)|(('kind', 'component'), ('literal', (0, 0)))"),
        t("Assign|f64|()|None|(#13,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'f'), ('axes', ()))"),
    ];
    call("boxed", &nodes, &[14], ("\"tab\", \"f\"", ""))
}

/// Whether the unit of the answer is written as a thread box, from its record and its text.
fn boxed(answer: &KernelAnswer) -> (bool, bool) {
    let unit = &answer.units[0];
    (
        unit.meta.put().to_text().contains("\"thread_box\":{"),
        unit.texts.iter().any(|t| t.text.contains("hawk_box_own")),
    )
}

#[test]
fn a_kernel_that_holds_nothing_is_still_written_as_a_thread_box() {
    let answer = lowered(&boxable_call(4));
    assert_eq!(answer.units[0].meta.body.team_planes, []);
    assert_eq!(boxed(&answer), (true, true));
}

#[test]
fn a_unit_that_holds_values_is_not_a_thread_box_as_its_box_copies_would_share_one_slice() {
    let answer = lowered(&boxable_call(33));
    assert_eq!(held(&answer), [(PlaneUnit::Sample, 1089, true)]);
    assert_eq!(boxed(&answer), (false, false));
}
