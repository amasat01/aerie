//! The forward-derivative stage of a Cholesky factor, `y = ok ? a @ b : 0` at 33 x 33 with one condition per sample: the product's
//! one use is an arm of a select against a constant, and the select's one use the whole store of `y`. On a plain stage the product
//! is written straight into the store's slice under the condition, with no plane and no frame array. Where the stores are not the
//! slice of a plane (a group, a compensated sink) the plan holds the product as before, and the text is the one it always was.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod merge_input;
mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};
use std::fmt::Write;

/// The bytes of one 33 x 33 matrix of doubles, the plane a held product would take.
const MATRIX_BYTES: usize = 33 * 33 * 8;

/// How the kernel is stated: the stores of the select, the sink of the stage and whether the stores sit in a group.
#[derive(Clone, Copy)]
enum Shape {
    /// The select is stored once into `y`.
    Once,
    /// The select is stored into `y` and into `z`: two readers, so the plan holds the product as it always did.
    Twice,
    /// The stores of `Once` sit in a group.
    Group,
    /// The stores of `Once` write through a compensated sink.
    Compensated,
}

/// The nodes of the kernel, the select class and its operands as the front end states them.
fn nodes(shape: Shape) -> (Vec<String>, Vec<usize>) {
    let leaf = |name: &str| {
        format!("Leaf|f64|(33, 33)|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))")
    };
    let store = |name: &str, of: usize| {
        format!("Assign|f64|(33, 33)|None|(#{of},)|(('kind', 'assign'), ('role', 'mutable'), ('name', '{name}'), ('axes', ()))")
    };
    let mut list: Vec<String> = vec![
        leaf("a"),
        leaf("b"),
        "SampleIndex|i32|()|None|()|()".into(),
        "Const|f64|()|None|()|(('literal', 0.0),)".into(),
        "Const|i32|()|None|()|(('literal', 1),)".into(),
        "Op|bool|()|None|(#2, #4)|(('kind', 'gt'), ('literal', None))".into(),
        "Op|f64|(33, 33)|None|(#0, #1)|(('kind', 'mm'), ('literal', None))".into(),
        "Op|f64|(33, 33)|None|(#3,)|(('kind', 'splat'), ('literal', None))".into(),
        "Select|f64|(33, 33)|None|(#5, #6, #7)|()".into(),
        store("y", 8),
    ];
    let mut sinks = vec![9];
    if matches!(shape, Shape::Twice) {
        list.push(store("z", 8));
        sinks.push(10);
    }
    if matches!(shape, Shape::Group) {
        list.push("Leaf|int32|()|'index'|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))".into());
        list.push("Op|i32|()|None|(#10,)|(('kind', 'cast'), ('literal', 'i32'))".into());
        list.push("Group|bool|()|None|(#11,)|(('membership', 'key'), ('count', None), ('grid', ()), ('axes', ()), ('max_size', 8), ('keys', 4), ('scratch', ()), ('body_sinks', (#9,)))".into());
        sinks = vec![12];
    }
    (list, sinks)
}

/// The call of the kernel `name` in the shape `shape`.
fn call(name: &str, shape: Shape) -> typed::Call {
    let (list, sinks) = nodes(shape);
    let mut text = String::from("raptor.ir.dump/3\n");
    for node in &list {
        writeln!(text, "n|{node}").unwrap();
    }
    for sink in &sinks {
        writeln!(text, "root|#{sink}").unwrap();
    }
    let named: Vec<String> = sinks.iter().map(ToString::to_string).collect();
    let member = format!(
        r#"{{"declared": [], "exempt": ["fused_steps"], "name": "{name}", "sinks": [{}]}}"#,
        named.join(", ")
    );
    let (sink, planes) = match shape {
        Shape::Compensated => (
            r#"{"Compensated": {"plane": "comp", "output_names": []}}"#,
            r#""a", "b", "y", "comp""#,
        ),
        Shape::Twice => (r#""Plain""#, r#""a", "b", "y", "z""#),
        Shape::Group => (r#""Plain""#, r#""a", "b", "y", "k""#),
        Shape::Once => (r#""Plain""#, r#""a", "b", "y""#),
    };
    let request = format!(
        r#"{{"body": {{"Plain": {member}}}, "exports_block": false, "kind": {{"active_set": false, "guard": "Default", "samples": null, "sink": {sink}}}, "sample_space": [{{}}], "name": "{name}", "planes": [{planes}], "steps": 1, "precision": "Float64", "target": "host"}}"#
    );
    typed::stated(name, Contract::parse(&request).expect("a request").0, text)
}

/// The lowering of the kernel in the shape `shape` for `target`.
fn lowered(shape: Shape, target: Target) -> KernelAnswer {
    let call = call("factor", shape);
    let request = typed::request_for(&call, target, false);
    typed::run_on(&call, &request, Some("sm_75")).expect("the kernel lowers")
}

/// The text of the one unit of the answer.
fn text_of(answer: &KernelAnswer) -> &str {
    assert_eq!(answer.units.len(), 1);
    &answer.units[0].texts[0].text
}

/// The description of the one unit of the answer built alone for the host.
fn described(answer: &KernelAnswer) -> Json {
    let merged =
        aerie_lowering::lower::merge(&merge_input::input(&["host"], &[&answer.to_json()])).unwrap();
    let merged = KernelAnswer::from_json(&merged).expect("a merged answer");
    let text = merged.units[0].description.clone().expect("a description");
    Contract::parse(&text).unwrap().0
}

/// The values and bytes the description states for the local arrays, none stated as zero.
fn local_arrays(answer: &KernelAnswer) -> (i64, i64) {
    let description = described(answer);
    let Some(arrays) = description.get("local_arrays") else {
        return (0, 0);
    };
    let field = |name: &str| arrays.get(name).and_then(Json::int).expect(name);
    (field("values"), field("bytes"))
}

/// The lines of the text that spell the guard, the product written into the store's slice under the condition.
fn guard_lines(text: &str) -> usize {
    text.lines().filter(|l| l.contains("hawk_gd")).count()
}

/// The arrays of the body's own frame, one line each.
fn frame_lines(text: &str) -> usize {
    text.lines()
        .filter(|l| l.contains("alignas(64) Real hawk_fr"))
        .count()
}

#[test]
fn the_product_of_a_factors_forward_derivative_is_written_under_its_condition_with_no_plane_on_the_host(
) {
    let answer = lowered(Shape::Once, Target::Host);
    let text = text_of(&answer);
    assert!(guard_lines(text) > 0, "{text}");
    assert!(text.contains("matMat(hawk_gd"), "{text}");
    assert_eq!(frame_lines(text), 0, "{text}");
    assert!(!text.contains("hd0"), "{text}");
    // the plane the held product took is gone from the description: the same kernel with a second reader of the select keeps it
    let held = lowered(Shape::Twice, Target::Host);
    assert_eq!(guard_lines(text_of(&held)), 0, "{}", text_of(&held));
    let (kept, guarded) = (local_arrays(&held), local_arrays(&answer));
    assert_eq!(guarded, (0, 0));
    assert!(
        kept.0 > 0 && kept.1 >= i64::try_from(MATRIX_BYTES).unwrap(),
        "{kept:?}"
    );
    println!("local_arrays before {kept:?} after {guarded:?}");
}

#[test]
fn the_product_is_written_under_its_condition_with_no_plane_on_the_device_too() {
    let answer = lowered(Shape::Once, Target::Device);
    let text = text_of(&answer);
    assert!(guard_lines(text) > 0, "{text}");
    assert!(!text.contains("hd0"), "{text}");
    assert_eq!(answer.units[0].meta.body.team_planes.len(), 0);
    let held = lowered(Shape::Twice, Target::Device);
    assert_eq!(guard_lines(text_of(&held)), 0);
    assert_ne!(held.units[0].meta.body.team_planes.len(), 0);
}

#[test]
fn a_compensated_sink_stores_through_its_correction_plane_and_the_plan_still_holds_the_product() {
    let host = lowered(Shape::Compensated, Target::Host);
    assert_eq!(guard_lines(text_of(&host)), 0, "{}", text_of(&host));
    // the held product is the one plane of the figure the guarded stage drops
    assert_eq!(
        local_arrays(&host),
        (1, i64::try_from(MATRIX_BYTES).unwrap())
    );
    let device = lowered(Shape::Compensated, Target::Device);
    assert_eq!(guard_lines(text_of(&device)), 0);
    assert_ne!(device.units[0].meta.body.team_planes.len(), 0);
}

#[test]
fn a_key_group_keeps_its_sliced_stores_and_its_text_has_no_guard() {
    let host = lowered(Shape::Group, Target::Host);
    assert_eq!(guard_lines(text_of(&host)), 0, "{}", text_of(&host));
    // a device group has no frame, and nothing was held for the product before the guard either: it is refused by name
    let call = call("factor", Shape::Group);
    let request = typed::request_for(&call, Target::Device, false);
    let refusal =
        typed::run_on(&call, &request, Some("sm_75")).expect_err("no plane for the product");
    assert!(
        refusal.contains("is read whole where no plane holds it"),
        "{refusal}"
    );
}
