//! A unit that holds values is never a thread box, on any target and at any stride between the lanes: it is planned and written one
//! sample per thread. A unit that holds nothing is a thread box.
//! The kernel builds, per sample, a vector of `n` entries, an `n x n` outer product of it and the square of the square of that, so
//! it holds values above the thread limit when `n` is 33 and nothing when `n` is 4. Its samples are two axes (a sample divided by
//! `split`) and it reads a table at the fast axis only, so its lanes run along the slow axis at a stride of `split`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_lowering::lower::unit_meta::Wire;
use aerie_replay::Target;
use aether_contract::json::Contract;
use std::fmt::Write;

/// How the kernel is written: as one body, as two paths (a body and a single step), with a compensated sum, or with a terminated
/// flag a walk reads.
#[derive(Clone, Copy, Debug)]
enum Writing {
    Plain,
    TwoPaths,
    Compensated,
    Terminated,
}

/// The call of the kernel over `n` entries whose samples are divided by `split`, written as `writing`.
fn boxable_call(n: usize, split: i64, writing: Writing) -> typed::Call {
    let t = |s: &str| s.to_string();
    let matrix = |kind: &str, a: usize, b: usize| {
        format!("Op|f64|({n}, {n})|None|(#{a}, #{b})|(('kind', '{kind}'), ('literal', None))")
    };
    let nodes: Vec<String> = vec![
        t("Leaf|f64|()|None|()|(('kind', 'table_read'), ('role', 'lookup'), ('name', 'tab'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))"),
        t("SampleIndex|i32|()|None|()|()"),
        format!("Const|i32|()|None|()|(('literal', {split}),)"),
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
    let mut text = String::from("raptor.ir.dump/3\n");
    for node in &nodes {
        writeln!(text, "n|{node}").unwrap();
    }
    text.push_str("root|#14\n");
    let declared = match writing {
        Writing::Terminated => {
            r#"{"dtype": "Bool", "name": "terminated", "role": "Terminated", "shape": []}"#
        }
        _ => "",
    };
    let member = format!(
        r#"{{"declared": [{declared}], "exempt": ["fused_steps"], "name": "boxed", "sinks": [14]}}"#
    );
    let steps = match writing {
        Writing::TwoPaths => format!(r#""one_step": {member}, "steps": "auto", "steps_max": 64"#),
        _ => r#""steps": 1"#.to_string(),
    };
    let sink = match writing {
        Writing::Compensated => r#"{"Compensated": {"plane": "comp", "output_names": []}}"#,
        _ => r#""Plain""#,
    };
    let planes = match writing {
        Writing::Compensated => r#""tab", "f", "comp""#,
        _ => r#""tab", "f""#,
    };
    let request = format!(
        r#"{{"body": {{"Plain": {member}}}, "exports_block": false, "kind": {{"active_set": false, "guard": "Default", "samples": null, "sink": {sink}}}, "sample_space": [{{}}], "name": "boxed", "planes": [{planes}], {steps}, "precision": "Float64", "target": "host"}}"#
    );
    typed::stated(
        "boxed",
        Contract::parse(&request).expect("a request").0,
        text,
    )
}

/// The lowering of the kernel for `target`, the device for an architecture whose card is known.
fn lowered(target: Target, (n, split): (usize, i64)) -> KernelAnswer {
    lowered_as(target, (n, split), Writing::Plain)
}

/// [`lowered`] for a kernel written as `writing`.
fn lowered_as(target: Target, (n, split): (usize, i64), writing: Writing) -> KernelAnswer {
    lowered_in(target, (n, split), writing).expect("the kernel lowers")
}

/// The lowering of the kernel written as `writing`, or the reason it is refused.
fn lowered_in(
    target: Target,
    (n, split): (usize, i64),
    writing: Writing,
) -> Result<KernelAnswer, String> {
    let call = boxable_call(n, split, writing);
    let request = typed::request_for(&call, target, false);
    typed::run_on(&call, &request, Some("sm_75"))
}

/// What the answer states of the unit: whether it holds planes, whether its record names a thread box, and the stride of that box.
fn shape(answer: &KernelAnswer) -> (bool, bool, Option<i64>) {
    assert_eq!(answer.units.len(), 1);
    let unit = &answer.units[0];
    let record = unit.meta.put().to_text();
    let stride = record
        .split_once("\"thread_box\":{")
        .and_then(|(_, rest)| rest.split_once("\"stride\":"))
        .and_then(|(_, rest)| {
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            digits.parse().ok()
        });
    let written = unit.texts.iter().any(|t| t.text.contains("hawk_box_own"));
    assert_eq!(
        record.contains("\"thread_box\":{"),
        written,
        "record and text agree"
    );
    (!unit.meta.body.team_planes.is_empty(), written, stride)
}

#[test]
fn a_unit_that_holds_values_is_planned_and_written_unboxed_at_every_stride_on_both_targets() {
    for target in [Target::Host, Target::Device] {
        for split in [8_i64, 16, 32, 256] {
            let (held, boxed, stride) = shape(&lowered(target, (33, split)));
            assert_eq!(
                (held, boxed, stride),
                (keeps_planes(target), false, None),
                "{target:?} at {split}"
            );
        }
    }
}

/// Whether the target keeps the held values in planes: the device does, element-major; the host keeps a value that stays inside
/// one sample's run of the body in the body's frame, with no plane.
fn keeps_planes(target: Target) -> bool {
    target == Target::Device
}

/// The text of the unit of the answer for `target`.
fn text_of(target: Target, split: i64) -> String {
    lowered(target, (33, split)).units[0].texts[0].text.clone()
}

#[test]
fn a_device_unit_that_holds_values_keeps_its_held_planes_element_major_and_the_host_keeps_them_in_the_frame(
) {
    // element-major, a value's slice is the named view of the plane at the sample; on the host, an array of the body's own frame
    let device = text_of(Target::Device, 256);
    assert!(device.contains("hawk_hd0_10_v[i]"), "{device}");
    let host = text_of(Target::Host, 256);
    assert!(host.contains("alignas(64) Real hawk_fr"), "{host}");
    assert!(!host.contains("lut_hd"), "{host}");
}

#[test]
fn a_unit_that_holds_nothing_is_a_thread_box_at_every_stride_on_both_targets() {
    for target in [Target::Host, Target::Device] {
        for split in [8_i64, 16, 32, 256] {
            let (held, boxed, stride) = shape(&lowered(target, (4, split)));
            assert_eq!(
                (held, boxed, stride),
                (false, true, Some(split)),
                "{target:?} at {split}"
            );
        }
    }
}

#[test]
fn a_unit_written_as_two_paths_that_holds_values_stays_one_sample_at_a_time() {
    for target in [Target::Host, Target::Device] {
        let (held, boxed, stride) = shape(&lowered_as(target, (33, 256), Writing::TwoPaths));
        assert_eq!(
            (held, boxed, stride),
            (keeps_planes(target), false, None),
            "{target:?}"
        );
    }
}

#[test]
fn a_unit_that_holds_values_with_a_sum_or_a_flag_its_box_text_cannot_hold_is_planned_and_written_unboxed(
) {
    for target in [Target::Host, Target::Device] {
        for writing in [Writing::Compensated, Writing::Terminated] {
            let answer = lowered_in(target, (33, 256), writing)
                .unwrap_or_else(|why| panic!("{target:?} {writing:?}: {why}"));
            let (held, boxed, stride) = shape(&answer);
            assert_eq!(
                (held, boxed, stride),
                (keeps_planes(target), false, None),
                "{target:?} {writing:?}"
            );
        }
    }
}

#[test]
fn a_host_unit_whose_values_do_not_fit_the_frame_keeps_the_ones_that_do_not_in_planes_and_is_still_unboxed(
) {
    // three matrices of 100 x 100 entries are 240 000 bytes, above the 131 072 the body's frame may take
    let answer = lowered(Target::Host, (100, 256));
    let (held, boxed, stride) = shape(&answer);
    assert_eq!((held, boxed, stride), (true, false, None));
    let text = &answer.units[0].texts[0].text;
    assert!(text.contains("lut_hd"), "{text}");
}

#[test]
fn a_host_unit_the_writer_gives_the_frame_the_plan_asked_for_is_written_without_a_refusal_at_every_size(
) {
    // the plan and the writer state the frame from the same facts: a disagreement is a refusal, not a text
    for n in [5_usize, 33, 60, 100] {
        let answer = lowered_in(Target::Host, (n, 256), Writing::Plain)
            .unwrap_or_else(|why| panic!("{n}: {why}"));
        assert_eq!(answer.units.len(), 1, "{n}");
    }
}

#[test]
fn a_host_request_with_a_group_other_than_one_is_written_with_the_frame_the_plan_gave() {
    // the lowering gives no frame to a request whose lanes cover more than one sample; the writer must ask for the same
    for group in [2_i64, 4, 8] {
        let call = boxable_call(33, 256, Writing::Plain);
        let mut request = typed::request_for(&call, Target::Host, false);
        request.group = group;
        let answer = typed::run_on(&call, &request, Some("sm_75"))
            .unwrap_or_else(|why| panic!("group {group}: {why}"));
        let text = &answer.units[0].texts[0].text;
        assert!(text.contains("lut_hd"), "group {group}: {text}");
        assert!(
            !text.contains("alignas(64) Real hawk_fr"),
            "group {group}: {text}"
        );
    }
}
