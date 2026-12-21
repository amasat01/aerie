//! The entry of every text the lowering writes binds the slots of its unit's meta: the same planes in the same order, for every
//! unit of every kernel of the fixture, whatever form the text is written in. The runtime hands the entry the handles of the unit's
//! slots in the order of the slot table; a text that binds another list is called with every handle after the first difference
//! shifted.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::lower::request::{KernelAnswer, UnitAnswer, WideForm};
use aerie_replay::Target;

/// The plane names the entry of `text` binds, in order, as its parameter list states them: a device entry names each handle
/// `p_<tag>_<plane>`, a host entry reads `params[<position>]` into a view named `<tag>_<plane>`.
fn bound_by(text: &str, entry: &str) -> Vec<String> {
    let after = |at: usize| &text[at..];
    if let Some(at) = text.find(&format!("{entry}_device(")) {
        let list = after(at);
        let list = &list[list.find('(').unwrap() + 1..list.find(')').unwrap()];
        return list
            .split(',')
            .filter_map(|param| param.split_whitespace().last())
            .filter_map(|name| name.strip_prefix("p_"))
            .filter_map(|name| name.split_once('_').map(|(_, plane)| plane.to_string()))
            .collect();
    }
    let at = text
        .find(&format!("{entry}_host("))
        .unwrap_or_else(|| panic!("no entry {entry} in the text"));
    let body = after(at);
    let mut found: Vec<(usize, String)> = vec![];
    let mut rest = 0;
    while let Some(next) = body[rest..].find("params[") {
        let place = rest + next;
        let digits: String = body[place + 7..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        let before = &body[..place];
        let eq = before.rfind(" =").expect("a view declaration");
        let view: String = before[..eq]
            .chars()
            .rev()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let index: usize = digits.parse().unwrap();
        if found.iter().all(|(held, _)| *held != index) {
            found.push((
                index,
                view.split_once('_')
                    .map_or(view.clone(), |(_, p)| p.to_string()),
            ));
        }
        rest = place + 7;
    }
    found.sort_by_key(|(index, _)| *index);
    found.into_iter().map(|(_, plane)| plane).collect()
}

/// The planes the unit's slot table hands the entry, in its order.
fn handed_by(unit: &UnitAnswer) -> Vec<String> {
    unit.meta
        .body
        .slots
        .iter()
        .map(|slot| slot.name.clone())
        .collect()
}

/// Every text of `answer` binds the slot table of its unit.
fn agree(what: &str, answer: &KernelAnswer) -> Vec<String> {
    let mut wrong = vec![];
    for unit in &answer.units {
        for text in &unit.texts {
            let (bound, handed) = (bound_by(&text.text, &text.entry), handed_by(unit));
            if bound != handed {
                wrong.push(format!(
                    "{what}: the text of {} binds {bound:?} where the slot table hands {handed:?}",
                    unit.meta.name
                ));
            }
        }
    }
    wrong
}

#[test]
fn the_entry_of_every_text_binds_the_slots_of_its_unit_in_order() {
    let mut wrong = vec![];
    for call in typed::calls() {
        wrong.extend(agree(&call.name, &typed::lowered(&call, true)));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn the_entry_of_the_warp_text_binds_the_slots_alone_and_beside_a_host() {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "fill_mask_device")
        .unwrap();
    let mut wrong = vec![];
    for beside in [false, true] {
        for form in [WideForm::Auto, WideForm::Team, WideForm::Thread] {
            let mut request = typed::request_for(&call, Target::Device, true);
            request.settings.wide_form = form;
            if beside {
                request.companions = vec!["host".into()];
                request.writers = vec![("host".into(), typed::writer_of("host"))];
            }
            let answer = typed::run(&call, &request).unwrap();
            wrong.extend(agree(&format!("beside a host {beside}, {form:?}"), &answer));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
