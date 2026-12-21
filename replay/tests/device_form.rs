//! The cut of a kernel is made once and is the shared description; a form only the device writes (a warp per lane) is applied by the
//! device library to its own text, whatever other libraries share the build.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::lower::request::{KernelAnswer, WideForm};
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};

/// The plain wide kernel the fixture lowers for the device, which the device writes as a warp per lane when it is alone.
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
            Target::Device => {
                request.companions = vec!["host".into()];
                request.writers = vec![("host".into(), typed::writer_of("host"))];
            }
            Target::Host => {
                // the leading library states the cut the host library lowers to
                let lead = answer(Target::Device, true, WideForm::Auto)?;
                request.peer = lead.peer.map(|record| ("cuda".to_string(), record));
                request.writers = vec![("cuda".into(), typed::writer_of("cuda"))];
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
    assert_eq!(
        shared(&host),
        shared(&alone),
        "the host library states the same cut"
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
