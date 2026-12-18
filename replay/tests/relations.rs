//! The relations of a request over the kernels of the fixture (`tests/data/typed_calls.jsonl`): a plane the run makes, sized like
//! another, needs no relation, a relation that names a plane the kernel does not have is refused by naming the plane, and a
//! malformed relation is refused by the member it gets wrong.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod typed;
use aether_writers::contract::{Contract, Json};

/// The call of the fixture whose request states relations and declares a plane the run makes (`like`), a winner plane.
fn related_call() -> typed::Call {
    typed::calls()
        .into_iter()
        .find(|call| call.name == "keyed_store_reversed_host")
        .expect("the reversed keyed store")
}

fn with_relations(call: &typed::Call, rows: &str) -> Result<(), String> {
    typed::lowered_after(call, &|members| {
        members.retain(|(n, _)| n != "relations");
        members.push(("relations".to_string(), Contract::parse(rows).unwrap().0));
    })
    .map(|_| ())
}

/// The call's own relations and one more row.
fn with_extra_relation(call: &typed::Call, row: &str) -> Result<(), String> {
    typed::lowered_after(call, &|members| {
        let extra = Contract::parse(row).unwrap().0;
        let (_, rows) = members.iter_mut().find(|(n, _)| n == "relations").unwrap();
        let Json::Arr(rows) = rows else {
            panic!("relations is a list")
        };
        rows.push(extra);
    })
    .map(|_| ())
}

#[test]
fn a_plane_the_run_makes_like_another_lowers_without_a_relation() {
    // the slot states the plane whose extents it takes; it is the gradient, tangent, cotangent or next value of no plane
    let call = related_call();
    typed::lowered_after(&call, &|members| members.retain(|(n, _)| n != "relations")).unwrap();
}

#[test]
fn a_relation_of_a_plane_the_kernel_lacks_is_refused_naming_it_and_an_of_outside_the_kernel_is_kept(
) {
    let call = related_call();
    let fine = typed::lowered_after(&call, &|_| {}).unwrap();
    let real = fine.units[0].meta.body.slots[0].name.clone();
    // `of` names the plane the relation's plane is of: a derived kernel need not bind it
    let outside = format!(r#"{{"plane":"{real}","of":"nowhere","kind":"gradient"}}"#);
    with_extra_relation(&call, &outside).unwrap();
    let ghost = format!(r#"{{"plane":"nowhere","of":"{real}","kind":"tangent"}}"#);
    let why = with_extra_relation(&call, &ghost).unwrap_err();
    assert!(
        why.contains("names plane 'nowhere', which is no plane of the kernel"),
        "{why}"
    );
}

#[test]
fn a_malformed_relation_is_refused_by_the_member_it_gets_wrong() {
    let call = related_call();
    for (rows, why) in [
        (r#"[{"plane":"a","of":"b","kind":"sideways"}]"#, "sideways"),
        (
            r#"[{"plane":"a","of":"a","kind":"gradient"}]"#,
            "derived from itself",
        ),
        (
            r#"[{"plane":"a","of":"b","kind":"gradient"},{"plane":"a","of":"c","kind":"next"}]"#,
            "derived twice",
        ),
        (r#"[{"plane":"a","of":"b"}]"#, "kind"),
        (r#"[{"plane":"a","kind":"gradient"}]"#, "of"),
        (
            r#"[{"plane":"a","of":"b","kind":"gradient","extra":1}]"#,
            "extra",
        ),
        (r#"[{"plane":3,"of":"b","kind":"gradient"}]"#, "not text"),
        ("[null]", "relations"),
        ("3", "not a list"),
    ] {
        let found = with_relations(&call, rows).unwrap_err();
        assert!(found.contains(why), "{rows}: {found}");
    }
    with_relations(&call, "[]").unwrap();
}

#[test]
fn a_next_value_the_kernel_does_not_bind_is_kept_when_a_cotangent_it_binds_names_it() {
    let call = related_call();
    let fine = typed::lowered_after(&call, &|_| {}).unwrap();
    let slots = &fine.units[0].meta.body.slots;
    let (cotangent, state) = (slots[0].name.clone(), slots[1].name.clone());
    let cotangent_row = format!(r#"{{"plane":"{cotangent}","of":"carried","kind":"cotangent"}}"#);
    let next_row = format!(r#"{{"plane":"carried","of":"{state}","kind":"next"}}"#);
    let answer = typed::lowered_after(&call, &|members| {
        let (_, rows) = members.iter_mut().find(|(n, _)| n == "relations").unwrap();
        let Json::Arr(rows) = rows else {
            panic!("relations is a list")
        };
        rows.push(Contract::parse(&cotangent_row).unwrap().0);
        rows.push(Contract::parse(&next_row).unwrap().0);
    })
    .unwrap_or_else(|why| panic!("{why}"));
    let description = answer.units[0].description.as_ref().unwrap();
    assert!(
        description.contains(&format!(r#""next_of":{{"carried":"{state}"}}"#)),
        "{description}"
    );
    // a next value no bound cotangent names is no plane of the kernel
    let why = with_extra_relation(&call, &next_row).unwrap_err();
    assert!(why.contains("names plane 'carried'"), "{why}");
}
