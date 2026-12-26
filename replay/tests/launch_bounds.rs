//! Launch bounds the request states meet the block the warp form fixes: a unit written as a warp per sample has its block fixed by the
//! warp form, so a stated bound is refused by name there; a unit that keeps its wide values in the thread keeps the stated bound,
//! which reaches the entry's prologue and the launch.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::lower::request::{KernelAnswer, WideForm};
use aerie_replay::Target;

/// What the device library answers to the fixture's plain wide kernel with launch bounds `(128, 4)` under `wide_form`.
fn lowered_with_bounds(wide_form: WideForm) -> Result<KernelAnswer, String> {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "fill_mask_device")
        .expect("the plain wide kernel is a line of the fixture");
    let mut request = typed::request_for(&call, Target::Device, true);
    request.settings.wide_form = wide_form;
    request.settings.launch_bounds = Some((128, 4));
    typed::run(&call, &request)
}

#[test]
fn launch_bounds_on_a_unit_the_lowering_writes_as_a_warp_per_sample_are_refused_naming_the_unit() {
    // the automatic choice turns the device-only kernel into a warp per sample, as the explicit team form does
    for form in [WideForm::Auto, WideForm::Team] {
        let why =
            lowered_with_bounds(form).expect_err("a stated bound on a warp per sample is refused");
        assert!(
            why.contains("launch_bounds (128, 4): 'fill_mask' is written as a warp per sample, whose block the warp form fixes")
                && why.contains("drop launch_bounds or state wide_form='thread'"),
            "{form:?}: {why}"
        );
    }
}

#[test]
fn launch_bounds_on_a_thread_form_unit_reach_the_prologue_and_the_launch() {
    let answer =
        lowered_with_bounds(WideForm::Thread).expect("the thread form takes the stated bound");
    let unit = &answer.units[0];
    assert_eq!(unit.meta.launch.block, 128);
    let text = &unit.texts[0].text;
    assert!(
        text.contains("__global__ void __launch_bounds__(128, 4) fill_mask"),
        "{text}"
    );
}
