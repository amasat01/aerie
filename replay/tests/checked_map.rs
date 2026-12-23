//! A kernel over a set of samples the caller builds is lowered as a checked unit: its map read is range-checked, it declares the
//! two fault cells the door makes, and its record states their slot. A prefix set and a kernel without a set state none.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_lowering::lower::unit_meta::{SlotRole, SLOT_SHARED, UNIT_CHECKED};
use aether_contract::json::{Contract, Json};

/// The fixture's sample kernel lowered over the set `samples` states (a request member text), or as it is when none is given.
fn lowered_over(samples: Option<&str>) -> KernelAnswer {
    call_over("square_over_c_host", samples)
}

/// The fixture's call `name` lowered over the set `samples` states (a request member text), or as it is when none is given.
fn call_over(name: &str, samples: Option<&str>) -> KernelAnswer {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == name)
        .expect("the fixture line");
    typed::lowered_after(&call, &|members| {
        if let Some(samples) = samples {
            let kind = format!(
                r#"{{"guard":"Default","active_set":false,"samples":{samples},"sink":"Plain"}}"#
            );
            members.retain(|(name, _)| name != "kind");
            members.push(("kind".into(), Contract::parse(&kind).unwrap().0));
        }
    })
    .expect("the kernel lowers")
}

#[test]
fn a_caller_map_unit_declares_the_fault_cells_and_states_their_slot() {
    let answer = lowered_over(Some(r#"{"bits":64,"prefix":false}"#));
    for unit in &answer.units {
        let meta = &unit.meta;
        let slots = &meta.body.slots;
        let at = slots
            .iter()
            .position(|s| s.name == "active_fault")
            .expect("the fault cells are a slot");
        let cells = &slots[at];
        assert_eq!(cells.role, SlotRole::Lookup);
        assert_eq!(cells.shape, [2]);
        assert_ne!(
            cells.flags & aerie_lowering::lower::unit_meta::SLOT_SHARED,
            0
        );
        assert_ne!(meta.flags & UNIT_CHECKED, 0);
        assert_eq!(
            meta.launch.index_map_slot,
            slots.iter().position(|s| s.name == "active_map")
        );
        // the meta source states the slot and the flag for the unit, and the text claims the map slot
        let record = format!("fault_slot, {at})");
        assert!(
            answer.meta_source.contains(&record),
            "{}",
            answer.meta_source
        );
        assert!(answer.meta_source.contains("EG_UNIT_CHECKED"));
        let map = meta.launch.index_map_slot.unwrap();
        let text = &unit.texts[0].text;
        assert!(text.contains("lut_active_fault"), "{text}");
        assert!(
            text.contains(&format!("compare_exchange_strong(hawk_unclaimed, {map})")),
            "{text}"
        );
        // the description lists nothing the caller binds for the cells and states them as the planes the door makes
        let description = Contract::parse(unit.description.as_deref().unwrap())
            .unwrap()
            .0;
        assert_eq!(
            description.get("door_made").map(Json::to_text).as_deref(),
            Some(r#"["active_fault"]"#)
        );
        for member in [
            "arg_spec",
            "planes",
            "plane_names",
            "slots",
            "arg_widths",
            "arg_shapes",
        ] {
            let stated = description
                .get(member)
                .map(Json::to_text)
                .unwrap_or_default();
            assert!(!stated.contains("active_fault"), "{member}: {stated}");
        }
    }
}

/// A kernel that sums over samples is cut into stages, and the unit that lists them is what the caller binds: under a caller's
/// map it declares the fault cells as one of its slots and is checked, as each of its stages is.
#[test]
fn the_unit_that_lists_the_stages_of_a_sum_over_a_caller_map_is_checked() {
    let answer = call_over("scaled_sum_host", Some(r#"{"bits":32,"prefix":false}"#));
    let listing = answer
        .units
        .iter()
        .find(|unit| !unit.meta.stages.is_empty())
        .expect("a unit lists the stages");
    let meta = &listing.meta;
    let cells = meta
        .body
        .slots
        .iter()
        .find(|s| s.name == "active_fault")
        .unwrap_or_else(|| panic!("{} declares no fault cells", meta.name));
    assert_ne!(cells.flags & SLOT_SHARED, 0);
    assert_ne!(meta.flags & UNIT_CHECKED, 0, "{}", meta.name);
}

#[test]
fn a_prefix_unit_and_a_kernel_without_a_set_are_unchecked() {
    for samples in [Some(r#"{"bits":32,"prefix":true}"#), None] {
        let answer = lowered_over(samples);
        assert!(!answer.meta_source.contains("EG_UNIT_CHECKED"));
        assert!(answer.meta_source.contains("fault_slot, -1)"));
        for unit in &answer.units {
            assert_eq!(unit.meta.flags & UNIT_CHECKED, 0);
            assert!(unit
                .meta
                .body
                .slots
                .iter()
                .all(|s| s.name != "active_fault"));
        }
    }
}

#[test]
fn a_kernel_without_a_set_may_name_a_parameter_after_the_fault_cells() {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "square_over_c_host")
        .expect("the fixture line");
    let call = typed::renamed(&call, "x", "active_fault");
    let answer = typed::lowered_after(&call, &|_| {}).expect("the kernel lowers");
    assert!(answer.meta_source.contains("fault_slot, -1)"));
    assert!(!answer.meta_source.contains("EG_UNIT_CHECKED"));
    for unit in &answer.units {
        let meta = &unit.meta;
        assert_eq!(meta.flags & UNIT_CHECKED, 0);
        let cells = meta
            .body
            .slots
            .iter()
            .find(|s| s.name == "active_fault")
            .expect("the parameter is a slot");
        assert_eq!(cells.flags & SLOT_SHARED, 0);
        let description = unit.description.as_deref().unwrap();
        assert!(description.contains("active_fault"), "{description}");
    }
}

#[test]
fn a_kind_stating_its_set_as_lanes_is_refused_naming_the_member() {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "square_over_c_host")
        .expect("the fixture line");
    let why = typed::lowered_after(&call, &|members| {
        let kind = r#"{"guard":"Default","active_set":false,"lanes":{"bits":32,"prefix":true},"sink":"Plain"}"#;
        members.retain(|(name, _)| name != "kind");
        members.push(("kind".into(), Contract::parse(kind).unwrap().0));
    })
    .expect_err("a kind with lanes is refused");
    assert!(why.contains("lanes"), "{why}");
    let accepted = lowered_over(Some(r#"{"bits":32,"prefix":true}"#));
    assert!(!accepted.meta_source.contains("EG_UNIT_CHECKED"));
}
