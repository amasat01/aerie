//! A `wide_form` value a library does not build is refused by that library from its own card: the cards list the values they
//! build, and the lowering checks the step's own card, never another step's.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::lower::request::WideForm;
use aerie_replay::Target;

/// What the library of `target` answers to the fixture's plain wide kernel for its target under `form`.
fn lowered(target: Target, name: &str, form: WideForm) -> Result<(), String> {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == name)
        .expect("a line of the fixture");
    let mut request = typed::request_for(&call, target, true);
    request.settings.wide_form = form;
    typed::run(&call, &request).map(|_| ())
}

/// Oracle: the sentence of the refusal, as the specification of the card member states it.
const HOST_REFUSAL: &str = r#"wide_form "team" is not one the target "host" builds: its card's wide_forms are ["auto", "thread"]"#;

#[test]
fn a_host_only_build_asking_the_team_form_is_refused_by_the_host_library_naming_its_card() {
    let why = lowered(Target::Host, "chain_host", WideForm::Team).unwrap_err();
    assert!(why.contains(HOST_REFUSAL), "{why}");
}

#[test]
fn the_host_step_of_a_device_and_host_build_refuses_the_team_form_the_device_step_builds() {
    // the device step of the same build takes it: its card lists team
    lowered(Target::Device, "fill_mask_device", WideForm::Team).expect("the device builds team");
    // the host step, asked with the same setting, refuses by its own card
    let why = lowered(Target::Host, "chain_host", WideForm::Team).unwrap_err();
    assert!(why.contains(HOST_REFUSAL), "{why}");
}

#[test]
fn the_forms_a_card_lists_are_taken_and_the_default_is_one_of_them() {
    for form in [WideForm::Auto, WideForm::Thread] {
        lowered(Target::Host, "chain_host", form).unwrap_or_else(|why| panic!("{form:?}: {why}"));
    }
    for form in [WideForm::Auto, WideForm::Thread, WideForm::Team] {
        lowered(Target::Device, "fill_mask_device", form)
            .unwrap_or_else(|why| panic!("{form:?}: {why}"));
    }
}
