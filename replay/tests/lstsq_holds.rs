//! A least-squares solve whose normal matrix is above the thread limit is lowered to its factorisation before the plan holds
//! values, so the plan sees the product the text will make and holds it: a solve of `n + 2` rows by `n` columns, with `n` of 9
//! (a Gram matrix of 81 elements, the first above 64) and 16, written alone and as a unit with a single step, on both targets.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_replay::Target;
use aether_contract::json::Contract;
use std::fmt::Write;

/// The call of the solve `x, info = lstsq(J, r)` over `n + 2` rows and `n` columns, with a single step beside the body when `steps`
/// is set.
fn lstsq_call(n: usize, steps: bool) -> typed::Call {
    let rows = n + 2;
    let nodes = [
        format!("Leaf|f64|({rows}, {n})|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'J'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))"),
        format!("Leaf|f64|({rows},)|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'r'), ('quantity', None), ('wire_index', 1), ('sorted', False), ('axes', ()))"),
        format!("Op|f64|({n},)|None|(#0, #1)|(('kind', 'lstsq'), ('literal', None))"),
        "Op|i32|()|None|(#0,)|(('kind', 'lstsq_info'), ('literal', None))".to_string(),
        format!("Assign|f64|({n},)|None|(#2,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'x'), ('axes', ()))"),
        "Assign|i32|()|None|(#3,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'i_x'), ('axes', ()))".to_string(),
    ];
    let mut text = String::from("raptor.ir.dump/3\n");
    for node in &nodes {
        writeln!(text, "n|{node}").unwrap();
    }
    text.push_str("root|#4\nroot|#5\n");
    let member =
        r#"{"declared": [], "exempt": ["fused_steps"], "name": "k_lstsq", "sinks": [4, 5]}"#;
    let steps = if steps {
        format!(r#""one_step": {member}, "steps": "auto", "steps_max": 64"#)
    } else {
        r#""steps": 1"#.to_string()
    };
    let request = format!(
        r#"{{"body": {{"Plain": {member}}}, "exports_block": false, "kind": {{"active_set": false, "guard": "Default", "samples": null, "sink": "Plain"}}, "sample_space": [{{}}], "name": "k_lstsq", "planes": ["J", "r", "x", "i_x"], {steps}, "precision": "Float64", "target": "host"}}"#
    );
    typed::stated(
        "k_lstsq",
        Contract::parse(&request).expect("a request").0,
        text,
    )
}

/// The lowering of the solve for `target`, or the reason it is refused.
fn lowered(target: Target, n: usize, steps: bool) -> Result<KernelAnswer, String> {
    let call = lstsq_call(n, steps);
    let request = typed::request_for(&call, target, false);
    typed::run_on(&call, &request, Some("sm_75"))
}

/// The slice sizes of the arrays the answer's units hold, in the order they are recorded.
fn held_sizes(answer: &KernelAnswer) -> Vec<i64> {
    answer
        .units
        .iter()
        .flat_map(|unit| unit.meta.body.team_planes.iter().map(|p| p.size))
        .collect()
}

/// The answer holds the normal matrix of `n` x `n` entries: in a plane of the answer on the device, and in an array of the body's own
/// frame, with no plane, on the host.
fn holds_matrix(answer: &KernelAnswer, target: Target, n: usize) {
    let size = i64::try_from(n * n).unwrap();
    if target == Target::Device {
        assert!(
            held_sizes(answer).contains(&size),
            "{target:?} n = {n}: {:?}",
            held_sizes(answer)
        );
        return;
    }
    assert_eq!(held_sizes(answer), [], "{target:?} n = {n}");
    let array = "alignas(64) Real hawk_fr";
    let framed = answer.units.iter().flat_map(|u| &u.texts).any(|t| {
        t.text
            .lines()
            .any(|line| line.contains(array) && line.contains(&format!("[{size}]")))
    });
    assert!(
        framed,
        "{target:?} n = {n}: no frame array of {size} entries"
    );
}

#[test]
fn a_solve_with_a_normal_matrix_above_the_thread_limit_holds_that_matrix_where_the_text_makes_it() {
    for target in [Target::Host, Target::Device] {
        for n in [9, 16] {
            let answer =
                lowered(target, n, false).unwrap_or_else(|why| panic!("{target:?} n = {n}: {why}"));
            holds_matrix(&answer, target, n);
        }
    }
}

#[test]
fn a_solve_written_with_a_single_step_holds_its_normal_matrix_in_both_paths() {
    for target in [Target::Host, Target::Device] {
        for n in [9, 16] {
            let answer =
                lowered(target, n, true).unwrap_or_else(|why| panic!("{target:?} n = {n}: {why}"));
            holds_matrix(&answer, target, n);
        }
    }
}

#[test]
fn a_solve_below_the_thread_limit_holds_nothing() {
    for target in [Target::Host, Target::Device] {
        let answer = lowered(target, 8, false).unwrap();
        assert_eq!(held_sizes(&answer), [], "{target:?}");
    }
}
