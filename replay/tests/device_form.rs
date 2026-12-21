//! The cut of a kernel is made once and is the shared description; a form only the device writes (a warp per lane) is applied by the
//! device library to its own text, whatever other libraries share the build.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod merge_input;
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
