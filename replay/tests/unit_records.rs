//! The records and texts of the units the lowering writes for kernels as the front end asks for them (`tests/data/typed_calls.jsonl`):
//! the stages of a split kernel, the block sums of a key, the units of an automatic dispatch group, the events of a stop rule, the
//! entry names of a device unit, the reverse of a kernel cut into stages and the matrix product of a dense contraction. The reference of each test is the property its name
//! states, worked out from the kernel's own definition in `regen_typed_calls.py`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod merge_input;
mod typed;
use aerie_lowering::lower::request::{IndexSet, KernelAnswer};
use aerie_lowering::lower::unit_meta::{
    DerivedRole, Dispatch, DispatchStrategy, LinkForm, SlotRole, UnitMeta, WideLayout, WireDtype,
};
use aerie_replay::Target;
use aether_contract::json::Json;
use aether_contract::types::MapBits;

/// The answer of the library for the line `name` of the fixture.
fn answer(name: &str) -> KernelAnswer {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == name)
        .unwrap_or_else(|| panic!("{name} is not a line of the fixture"));
    typed::lowered(&call, true)
}

/// The unit of `answer` named `name`.
fn unit<'a>(answer: &'a KernelAnswer, name: &str) -> &'a UnitMeta {
    let found = answer.units.iter().find(|u| u.meta.name == name);
    &found
        .unwrap_or_else(|| panic!("no unit {name} in {:?}", names(answer)))
        .meta
}

/// The names of the units of `answer`, in order.
fn names(answer: &KernelAnswer) -> Vec<&str> {
    answer.units.iter().map(|u| u.meta.name.as_str()).collect()
}

/// The positions of the sample-count slots of a unit, with their types.
fn sample_counts(meta: &UnitMeta) -> Vec<(usize, WireDtype)> {
    let slots = meta.body.slots.iter().enumerate();
    let counts = slots.filter(|(_, slot)| slot.role == SlotRole::Nsamples);
    counts.map(|(at, slot)| (at, slot.dtype)).collect()
}

/// The compensation planes the cells of a unit name, one list per cell that has any.
fn compensations(meta: &UnitMeta) -> Vec<Vec<usize>> {
    meta.body
        .cells
        .iter()
        .filter_map(|cell| cell.comp_slots.clone())
        .collect()
}

/// The only dispatch record of a unit.
fn dispatch(meta: &UnitMeta) -> &Dispatch {
    assert_eq!(meta.body.dispatches.len(), 1, "{}", meta.name);
    &meta.body.dispatches[0]
}

/// A unit by name with the compensation planes its cells name and the positions of its sample-count slots.
type StageRow<'a> = (&'a str, &'a [Vec<usize>], &'a [usize]);

/// A line of the fixture with the rows of its units.
type Kernel<'a> = (&'a str, &'a [StageRow<'a>]);

#[test]
fn a_stage_names_the_planes_that_compensate_its_sum_cells_and_the_sample_count_is_unsigned_32_bit()
{
    // each row is a kernel, and for each of its stages the compensation planes its sum cells name and the sample-count slots it
    // has: a stage compensates each sum of its rows with the plane next to it, and the count slot is one the runtime fills
    let rows: [Kernel; 3] = [
        (
            "scaled_sum_host",
            &[
                ("scaled_sum_source", &[], &[]),
                ("scaled_sum", &[vec![1]], &[]),
            ],
        ),
        (
            "standard_host",
            &[
                ("standard_source", &[], &[6]),
                ("standard", &[vec![1]], &[3]),
                ("standard_2", &[vec![1]], &[4]),
                ("standard_3", &[vec![2]], &[]),
            ],
        ),
        (
            "centred_host",
            &[
                ("centred_source", &[], &[2]),
                ("centred", &[vec![1, 3, 5]], &[7]),
            ],
        ),
    ];
    for (line, units) in rows {
        let lowered = answer(line);
        for (name, planes, counts) in units {
            let meta = unit(&lowered, name);
            assert_eq!(compensations(meta), *planes, "{line}: {name}");
            let found = sample_counts(meta);
            assert!(
                found.iter().all(|(_, dtype)| *dtype == WireDtype::Uint32),
                "{line}: {name}: {found:?}"
            );
            let at: Vec<usize> = found.iter().map(|(at, _)| *at).collect();
            assert_eq!(at, *counts, "{line}: {name}");
        }
    }
}

#[test]
fn a_block_sum_sink_states_its_payload_as_its_keyed_record_and_a_sorted_scatter_has_none() {
    // the payload of a block sum is the shape of the value summed over the rows of a key: a vector of 8 and a matrix of 8 by 8
    for (line, payload) in [("grad_host", vec![8]), ("gram_host", vec![8, 8])] {
        let lowered = answer(line);
        let found: Vec<&Vec<i64>> = lowered
            .units
            .iter()
            .flat_map(|u| u.meta.body.keyed.iter().map(|keyed| &keyed.payload))
            .collect();
        assert_eq!(found, [&payload], "{line}");
    }
    // a scatter over a sorted index sums a scalar per segment: no keyed record and a sink of no payload
    let lowered = answer("by_segment_host");
    let meta = unit(&lowered, "by_segment");
    assert_eq!(
        meta.body.keyed,
        [] as [aerie_lowering::lower::unit_meta::Keyed; 0]
    );
    let sink = meta.body.slots.iter().find(|s| s.name == "acc").unwrap();
    assert_eq!(sink.shape, [] as [i64; 0]);
}

#[test]
fn every_unit_of_a_dispatch_group_states_one_class_width_the_kernels_index_width() {
    // the reference: the class plane is a slot of each unit's walk, and every walk of a kernel is declared at the kernel's one
    // index width (unstated in these lines: 32 bits)
    for line in [
        "mix_auto_set_host",
        "mix_segmented_host",
        "fill_mask_seg_device",
    ] {
        let lowered = answer(line);
        let mut widths = vec![];
        for meta in lowered.units.iter().map(|u| &u.meta) {
            for record in &meta.body.dispatches {
                if let Some(at) = record.class_slot {
                    widths.push((meta.name.clone(), meta.body.slots[at].dtype));
                }
            }
        }
        assert!(!widths.is_empty(), "{line}: no unit states a class plane");
        assert!(
            widths.iter().all(|(_, dtype)| *dtype == WireDtype::Int32),
            "{line}: {widths:?}"
        );
    }
}

#[test]
fn the_classify_unit_of_a_static_segmented_group_holds_the_record_of_its_own() {
    let lowered = answer("mix_auto_set_host");
    let class = dispatch(unit(&lowered, "mix_auto__cls"));
    // the classify unit writes the class plane and lists no branch, no sweep and no classify unit of its own
    assert_eq!(class.strategy, DispatchStrategy::Segmented);
    assert!(class.class_slot.is_some_and(|slot| slot < 1_000));
    assert_eq!(class.k, 3);
    assert_eq!(
        (class.mix_slot, class.stale_slot, class.offsets_slot),
        (None, None, None)
    );
    assert!(class.classify.is_none() && class.branches.is_empty() && class.sweep.is_none());
    // the branch units list the classify unit and write no class plane: the group is static
    for branch in ["mix_auto__k0", "mix_auto__k1", "mix_auto__k2"] {
        let record = dispatch(unit(&lowered, branch));
        assert_eq!(record.strategy, DispatchStrategy::Segmented, "{branch}");
        assert_eq!(record.k, 3, "{branch}");
        assert_eq!(record.classify.as_ref().unwrap().name, "mix_auto__cls");
        assert_eq!((record.class_slot, record.stale_slot), (None, None));
        assert!(record.sweep.is_none(), "{branch}");
    }
}

/// The two answers of a build of the call for the host and the device, and the merge of them as the door joins them: the device
/// library leads and states the record the host lowers to.
fn lowered_for_both(call: &typed::Call) -> (KernelAnswer, KernelAnswer, KernelAnswer) {
    let lead = typed::request_for(call, Target::Device, false);
    let device = typed::run(call, &lead).unwrap_or_else(|why| panic!("device: {why}"));
    let beside = typed::request_for(call, Target::Host, false);
    let host = typed::run(call, &beside).unwrap_or_else(|why| panic!("host: {why}"));
    let answers = merge_input::input(&["cuda", "host"], &[&device.to_json(), &host.to_json()]);
    let merged = aerie_lowering::lower::merge(&answers)
        .unwrap_or_else(|why| panic!("merge: {}", why.reason));
    let merged = KernelAnswer::from_json(&merged).expect("the merged answer reads");
    (device, host, merged)
}

/// Oracle: a build for both targets joins the two answers only when every unit has one meta, so a fact the host answer states in a
/// unit's meta is one the device answer states too, with the same value; the merged meta is then each answer's own.
#[test]
fn an_automatic_group_built_for_both_targets_merges_to_one_meta_that_each_answer_states_alike() {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "mix_auto_set_host")
        .expect("a line of the fixture");
    let (device, host, merged) = lowered_for_both(&call);
    assert_eq!(names(&merged), names(&host));
    for unit in &merged.units {
        let targets: Vec<&str> = unit.texts.iter().map(|t| t.key.as_str()).collect();
        assert_eq!(targets, ["cuda", "host"], "{}", unit.meta.name);
    }
    let group = dispatch(unit(&merged, "mix_auto"));
    assert_eq!(group.strategy, DispatchStrategy::Auto);
    assert_eq!(group.branch_costs.len(), 3);
    assert_eq!(group, dispatch(unit(&host, "mix_auto")));
    assert_eq!(group, dispatch(unit(&device, "mix_auto")));
}

#[test]
fn each_branch_unit_of_a_segmented_kernel_lists_itself_alone_as_its_stage_with_scratch_of_its_own()
{
    // the branches are alternatives over runs of samples, never stages launched one after the other: a branch whose wide value is
    // placed in scratch records one stage (itself) and its placement plane, as a kernel that is not segmented does
    let lowered = answer("fill_mask_seg_device");
    for name in [
        "fill_mask_seg__k0",
        "fill_mask_seg__k1",
        "fill_mask_seg__k2",
    ] {
        let meta = unit(&lowered, name);
        let stages: Vec<&str> = meta.stages.iter().map(|s| s.unit.name.as_str()).collect();
        assert_eq!(stages, [name]);
        let planes: Vec<(&str, bool)> = meta
            .body
            .team_planes
            .iter()
            .map(|p| (p.name.as_str(), p.wide != WideLayout::None))
            .collect();
        assert_eq!(planes, [("hwd0", true)], "{name}");
    }
}

/// The answer of the device library for the line `name` with the fast entries asked.
fn answer_with_fast_entries(name: &str) -> KernelAnswer {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == name)
        .unwrap_or_else(|| panic!("{name} is not a line of the fixture"));
    let mut request = typed::request_for(&call, Target::Device, true);
    request.settings.fast_entries = true;
    typed::run(&call, &request).unwrap_or_else(|why| panic!("{name}: {why}"))
}

#[test]
fn a_device_unit_states_the_entry_names_its_image_holds_and_a_host_unit_states_none() {
    // the reference is the image the unit's argv builds: the range entry sits under the fast-entries macro, so it is named
    // only when the build defines the macro; the persistent entry of a unit with no active map sits outside it
    let device = answer("walker_device");
    let record = unit(&device, "walker")
        .record("cuda")
        .expect("a device record");
    assert_eq!(record.text("persist_function"), Some("walker_persist"));
    assert_eq!(record.text("range_function"), None);
    assert_eq!(device.units[0].defines, Vec::<(String, String)>::new());
    let text = &device.units[0]
        .texts
        .iter()
        .find(|t| t.key == "cuda")
        .expect("a device text")
        .text;
    assert!(text.contains("void walker_persist(") && text.contains("void walker_range("));
    let fast = answer_with_fast_entries("walker_device");
    let record = unit(&fast, "walker")
        .record("cuda")
        .expect("a device record");
    assert_eq!(record.text("persist_function"), Some("walker_persist"));
    assert_eq!(record.text("range_function"), Some("walker_range"));
    assert!(fast.units[0]
        .defines
        .iter()
        .any(|(_, define)| define == "HAWK_FAST_ENTRIES=1"));
    let host = answer("walker_host");
    let record = unit(&host, "walker").record("host").expect("a host record");
    assert_eq!(record.text("persist_function"), None);
    assert_eq!(record.text("range_function"), None);
    assert!(unit(&host, "walker").record("cuda").is_none());
}

#[test]
fn a_device_entry_is_exported_under_its_unit_name_and_a_suffix_so_no_unit_name_is_a_keyword() {
    // the reference is the host text's own form (`<name>_host`): a unit named `double` exports `double_device`, which is no keyword
    let answer = answer("double_device");
    assert_eq!(
        unit(&answer, "double")
            .record("cuda")
            .and_then(|record| record.entry.as_deref()),
        Some("double_device")
    );
    let text = &answer.units[0]
        .texts
        .iter()
        .find(|t| t.key == "cuda")
        .expect("a device text")
        .text;
    assert!(text.contains("void double_device("), "{text}");
    assert!(!text.contains("void double("), "{text}");
}

#[test]
fn an_asked_set_adds_its_units_and_the_references_to_them_and_changes_nothing_else() {
    let (plain, asked) = (answer("mix_auto_host"), answer("mix_auto_set_host"));
    assert_eq!(names(&plain), ["mix_auto"]);
    assert_eq!(
        names(&asked),
        [
            "mix_auto",
            "mix_auto__k0",
            "mix_auto__k1",
            "mix_auto__k2",
            "mix_auto__cls"
        ]
    );
    // the fused unit's text is the same
    let texts = |a: &KernelAnswer| -> Vec<String> {
        a.units[0].texts.iter().map(|t| t.text.clone()).collect()
    };
    assert_eq!(texts(&plain), texts(&asked));
    // its record differs by the references to the set's units and the digest that covers them, and nothing else
    let (before, after) = (unit(&plain, "mix_auto"), unit(&asked, "mix_auto"));
    let record = dispatch(after);
    assert_eq!(record.strategy, DispatchStrategy::Auto);
    assert_eq!(record.classify.as_ref().unwrap().name, "mix_auto__cls");
    let listed: Vec<&str> = record.branches.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(listed, ["mix_auto__k0", "mix_auto__k1", "mix_auto__k2"]);
    assert!(record.sweep.is_none());
    let mut stripped = after.clone();
    stripped.body.dispatches[0].classify = None;
    stripped.body.dispatches[0].branches.clear();
    // the digest of a unit covers the units it names
    stripped.digest.clone_from(&before.digest);
    assert_eq!(&stripped, before);
}

#[test]
fn the_units_of_an_asked_set_are_those_of_the_segmented_form_of_the_same_kernel() {
    let (asked, twin) = (answer("mix_auto_set_host"), answer("mix_segmented_host"));
    for name in [
        "mix_auto__k0",
        "mix_auto__k1",
        "mix_auto__k2",
        "mix_auto__cls",
    ] {
        let (ours, theirs) = (unit(&asked, name), unit(&twin, name));
        assert_eq!(ours, theirs, "{name}: the record");
        let text = |a: &KernelAnswer| {
            let found = a.units.iter().find(|u| u.meta.name == name).unwrap();
            found
                .texts
                .iter()
                .map(|t| t.text.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(text(&asked), text(&twin), "{name}: the text");
    }
}

#[test]
fn every_group_states_its_branch_count_and_every_sweep_is_the_switch_form() {
    // `mix_auto` has three branches: every record of its group says so, and the units of the set list three
    let lowered = answer("mix_auto_set_host");
    for unit in &lowered.units {
        let record = dispatch(&unit.meta);
        assert_eq!(record.k, 3, "{}", unit.meta.name);
        assert!(record.branches.is_empty() || record.branches.len() == 3);
    }
    // a segmented group whose selector the step writes answers with a sweep unit, which is the switch form over the active set
    let lowered = answer("mix_state_host");
    let sweep = dispatch(unit(&lowered, "mix_state__sweep"));
    assert_eq!((sweep.strategy, sweep.k), (DispatchStrategy::Switch, 3));
    for branch in ["mix_state__k0", "mix_state__k1", "mix_state__k2"] {
        let record = dispatch(unit(&lowered, branch));
        assert_eq!(record.sweep.as_ref().unwrap().name, "mix_state__sweep");
        assert_eq!(record.branches.len(), 3, "{branch}");
    }
}

#[test]
fn a_kernel_with_a_finish_states_as_many_events_as_its_stop_rule_has_comparisons() {
    // each stop rule of these kernels is one comparison (`below < 0`, `x > 1e9`, `cn >= steps`)
    for (line, name) in [
        ("event_untimed_host", "event_untimed"),
        ("walker_host", "walker"),
        ("walker_device", "walker"),
        ("fill_mask_seg_device", "fill_mask_seg__k0"),
    ] {
        let lowered = answer(line);
        let finish = unit(&lowered, name).finish.as_ref().unwrap();
        assert_eq!(finish.n_events, 1, "{line}");
    }
}

#[test]
fn a_dense_contraction_is_written_with_its_kernel_and_states_one_matrix_product() {
    // `spline_contract` sums 4 rows of a table of 4 by 3 against 5 staged samples: one product of the samples (4 by 5, stored the
    // other way round) with the table (4 by 3) into a result of 5 samples by 3 outputs
    let lowered = answer("spline_contract_host");
    let contraction = lowered.units[0]
        .contraction
        .as_ref()
        .expect("a contraction");
    assert_eq!(contraction.route, "gemm");
    let calls = &contraction.products.calls;
    assert_eq!(calls.len(), 1);
    let product = &calls[0];
    assert_eq!((product.a_rows, product.a_cols), (4, 5));
    assert_eq!((product.b_rows, product.b_cols), (4, 3));
    assert_eq!((product.c_rows, product.c_cols), (5, 3));
    let slot_name = |at: usize| lowered.units[0].meta.body.slots[at].name.as_str();
    assert_eq!(
        (
            slot_name(product.a_slot),
            slot_name(product.b_slot),
            slot_name(product.c_slot)
        ),
        ("feat", "w_fold", "y")
    );
    assert_eq!(
        lowered.units[0].meta.gemm.as_ref(),
        Some(&contraction.products)
    );
}

#[test]
fn the_reverse_a_recorded_graph_takes_of_a_keyed_store_is_a_cut_unit_that_links_the_plane_the_launch_finished(
) {
    let answer = answer("keyed_store_reversed_host");
    let lister = answer
        .units
        .iter()
        .find(|u| {
            u.meta
                .derived
                .as_ref()
                .is_some_and(|d| d.role == DerivedRole::StepVjp)
        })
        .unwrap_or_else(|| panic!("no step reverse in {:?}", names(&answer)))
        .meta
        .clone();
    // the reverse's own winners: one stage claims the samples, one gives the cotangents, and the unit that lists them has no entry
    assert!(lister.stages.len() >= 2, "{:?}", names(&answer));
    let slot = |name: &str| lister.body.slots.iter().position(|s| s.name == name);
    let finished = lister
        .derived
        .as_ref()
        .unwrap()
        .links
        .iter()
        .filter(|l| l.form == LinkForm::Finished)
        .map(|l| l.slot)
        .collect::<Vec<_>>();
    assert_eq!(
        finished,
        vec![slot("y").expect("the finished plane is a slot")]
    );
    // the plane the run makes for its winners is no slot of the unit the caller binds
    assert!(slot("bar_y_winner").is_none());
}

#[test]
fn a_plane_of_winner_samples_is_stated_once_beside_the_plane_it_ranks_in_each_unit_that_lists_it() {
    // the reverse of a keyed store ranks the samples that stored into `y`; its two stages both list the ranking, and a plane the
    // stages read and write under two roles is still one ranking
    let answer = answer("keyed_store_reversed_host");
    let ranked = |meta: &UnitMeta| {
        let name = |at: usize| meta.body.slots[at].name.as_str();
        meta.body
            .winners
            .iter()
            .map(|r| (name(r.slot).to_string(), name(r.of_slot).to_string()))
            .collect::<Vec<_>>()
    };
    let pair = vec![("bar_y_winner".to_string(), "y".to_string())];
    for unit in &answer.units {
        let lists = matches!(
            unit.meta.name.as_str(),
            "keyed_store_vjp" | "keyed_store_vjp_2"
        );
        let wanted = if lists { pair.clone() } else { vec![] };
        assert_eq!(ranked(&unit.meta), wanted, "{}", unit.meta.name);
    }
}

/// Oracle: the fixture's request declares `bar_y_winner` a `Uint32` plane, the unsigned plane of the 32-bit index width its kernel
/// has (it states none); all ones is 2^32 - 1, the sample number no sample has.
#[test]
fn a_winner_plane_is_stated_unsigned_in_the_slot_the_scratch_plane_and_the_description_with_an_all_ones_fill(
) {
    let answer = answer("keyed_store_reversed_host");
    let (mut scratch, mut described) = (0, 0);
    for unit in &answer.units {
        let meta = &unit.meta;
        for slot in meta.body.slots.iter().filter(|s| s.name == "bar_y_winner") {
            assert_eq!(slot.dtype, WireDtype::Uint32, "{}", meta.name);
        }
        for plane in meta
            .body
            .team_planes
            .iter()
            .filter(|p| p.name == "bar_y_winner")
        {
            scratch += 1;
            assert_eq!(plane.dtype, WireDtype::Uint32, "{}", meta.name);
            assert!(
                plane.fill_promised && plane.fill == i64::from(u32::MAX),
                "{}",
                meta.name
            );
        }
        // the first stage's description carries the scratch planes of the unit that lists the stages
        let description: codec::json::J =
            codec::json::parse(unit.description.as_ref().expect("a description"))
                .expect("it is JSON");
        let stated = description
            .get("team_planes")
            .and_then(|planes| planes.get("bar_y_winner"));
        if let Some(stated) = stated {
            described += 1;
            assert_eq!(
                stated.get("dtype").and_then(codec::json::J::str),
                Some("uint32"),
                "{}",
                meta.name
            );
        }
    }
    assert!(
        scratch > 0 && described > 0,
        "the reverse makes the winner plane as scratch"
    );
}

/// Oracle: the kernel `whole_sum` of `regen_typed_calls.py` is cut at its whole-run sum into a lister and two stages, and its
/// reverse is stated against the lister: every link of the reverse names a slot the lister holds, under the name the reverse's own
/// slot has (or, for a cotangent and a gradient, that of the plane they belong to), and both targets build the same units.
#[test]
fn the_reverse_of_a_kernel_cut_at_a_whole_run_sum_is_stated_against_the_unit_that_lists_its_stages_on_both_targets(
) {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "whole_sum_reversed_host")
        .expect("a line of the fixture");
    let (device, host, merged) = lowered_for_both(&call);
    assert_eq!(names(&device), names(&host));
    assert_eq!(names(&merged), names(&host));
    let primal = &merged.units[0].meta;
    assert!(
        !primal.stages.is_empty() && merged.units[0].texts.is_empty(),
        "the first unit lists the stages of the primal: {:?}",
        names(&merged)
    );
    let reverse = merged
        .units
        .iter()
        .find(|u| {
            u.meta
                .derived
                .as_ref()
                .is_some_and(|d| d.role == DerivedRole::StepVjp)
        })
        .unwrap_or_else(|| panic!("no step reverse in {:?}", names(&merged)))
        .meta
        .clone();
    let derived = reverse.derived.as_ref().unwrap();
    assert_eq!(derived.of_unit, 0, "the primal is the lister");
    let own = |at: usize| reverse.body.slots[at].name.as_str();
    let primal_slot = |at: usize| primal.body.slots[at].name.as_str();
    let linked: Vec<(&str, LinkForm, &str)> = derived
        .links
        .iter()
        .map(|l| (own(l.slot), l.form, primal_slot(l.of_slot.unwrap())))
        .collect();
    for want in [
        ("x", LinkForm::Value, "x"),
        ("a", LinkForm::Value, "a"),
        ("bar_total", LinkForm::AdjointIn, "total"),
        ("bar_x", LinkForm::Grad, "x"),
        ("bar_a", LinkForm::Grad, "a"),
    ] {
        assert!(linked.contains(&want), "{want:?} is not in {linked:?}");
    }
    assert!(derived
        .links
        .iter()
        .all(|l| reverse.body.slots[l.slot].role != SlotRole::Nsamples));
    for unit in merged.units.iter().filter(|u| !u.texts.is_empty()) {
        let targets: Vec<&str> = unit.texts.iter().map(|t| t.key.as_str()).collect();
        assert_eq!(targets, ["cuda", "host"], "{}", unit.meta.name);
    }
}

#[test]
fn a_block_sums_factor_planes_over_a_callers_map_start_at_zero_and_without_one_promise_nothing() {
    // the block sum of `grad` copies its two factors into scratch; over a map a row no listed sample writes is read by the team, so
    // its factors must be zero at the start of every run; over every sample each row is written before it is read
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == "grad_host")
        .expect("grad_host is a line of the fixture");
    for over_map in [false, true] {
        let mut request = typed::request_for(&call, Target::Host, true);
        request.kind.samples = over_map.then_some(IndexSet {
            bits: MapBits::B32,
            prefix: false,
        });
        let lowered = typed::run(&call, &request).unwrap_or_else(|why| panic!("{why}"));
        let planes: Vec<(&str, bool, i64)> = unit(&lowered, "grad_source")
            .body
            .team_planes
            .iter()
            .map(|plane| (plane.name.as_str(), plane.fill_promised, plane.fill))
            .collect();
        assert_eq!(
            planes,
            [("tmb0_u", over_map, 0), ("tmb0_v", over_map, 0)],
            "over a map: {over_map}"
        );
    }
}

/// The line `name` of the fixture lowered for a kernel that states the index width `bits`: the request states `index_width`, and
/// at 64 a line whose uint32 nodes and slots are all sample numbers (`sample_numbers`: its winner planes and the nodes that compute
/// them) states them as the unsigned plane of 64 bits, as the front end types them for such a kernel.
fn lowered_at_index_width(name: &str, sample_numbers: bool, bits: u32) -> KernelAnswer {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == name)
        .unwrap_or_else(|| panic!("{name} is not a line of the fixture"));
    let call = if bits == 64 && sample_numbers {
        typed::retyped(&call, "uint32", "uint64")
    } else {
        call
    };
    typed::lowered_after(&call, &|members| {
        members.push(("index_width".into(), Json::Num(bits.to_string())));
    })
    .unwrap_or_else(|why| panic!("{name} at index width {bits}: {why}"))
}

/// The defines of every build the merge of `answer` alone asks for.
fn build_defines(answer: &KernelAnswer) -> Vec<Vec<String>> {
    let input = merge_input::input(&["host"], &[&answer.to_json()]);
    let merged = KernelAnswer::from_json(&aerie_lowering::lower::merge(&input).unwrap()).unwrap();
    assert_ne!(merged.builds.len(), 0, "the merge asks for builds");
    merged
        .builds
        .iter()
        .map(|build| {
            let defines = build.ask.get("defines").expect("the ask states defines");
            defines
                .arr()
                .iter()
                .filter_map(|d| d.str().map(String::from))
                .collect()
        })
        .collect()
}

/// Oracle: the specification of the integer table and of the address width: a kernel of index width 64 holds sample numbers in uint64
/// planes filled with all ones (64 one bits, which the wire's signed 64-bit fill reads as -1) and counts its finished samples in a
/// uint64 cell; its units have 8-byte addresses, which the build states as `RAPTOR_ADDRESS_BITS=64` (the define the backend passes
/// as `-D`), so no sample number past 2^32 wraps. At index width 32 the planes are uint32, the addresses 4 bytes, and no such define.
#[test]
fn a_kernel_of_index_width_64_lowers_to_uint64_winner_and_finish_planes_in_units_of_8_byte_addresses_built_with_the_wide_define(
) {
    for (bits, wire, fill, bytes) in [
        (64, WireDtype::Uint64, -1, 8),
        (32, WireDtype::Uint32, i64::from(u32::MAX), 4),
    ] {
        let (mut winners, mut planes, mut counters) = (0, 0, 0);
        // the walker's uint32 slot counts the branch mix, which is no sample number
        for (name, sample_numbers) in [("keyed_store_reversed_host", true), ("walker_host", false)]
        {
            let answer = lowered_at_index_width(name, sample_numbers, bits);
            for unit in &answer.units {
                let meta = &unit.meta;
                assert_eq!(meta.address_bytes, bytes, "{} at {bits}", meta.name);
                let slots = &meta.body.slots;
                for winner in &meta.body.winners {
                    winners += 1;
                    assert_eq!(slots[winner.slot].dtype, wire, "{} at {bits}", meta.name);
                }
                for plane in meta
                    .body
                    .team_planes
                    .iter()
                    .filter(|p| p.name.ends_with("_winner"))
                {
                    planes += 1;
                    assert_eq!(plane.dtype, wire, "{} at {bits}", meta.name);
                    assert!(
                        plane.fill_promised && plane.fill == fill,
                        "{} at {bits}",
                        meta.name
                    );
                }
                if let Some(finish) = &meta.finish {
                    counters += 1;
                    assert_eq!(
                        slots[finish.counter_slot].dtype, wire,
                        "{} at {bits}",
                        meta.name
                    );
                }
            }
            let wide = "RAPTOR_ADDRESS_BITS=64".to_string();
            for defines in build_defines(&answer) {
                assert_eq!(
                    defines.contains(&wide),
                    bits == 64,
                    "{name} at {bits}: {defines:?}"
                );
            }
        }
        assert!(
            winners > 0 && planes > 0 && counters > 0,
            "at {bits}: {winners} {planes} {counters}"
        );
    }
}

/// The meta of the unit library the binding's own tests load (`binding/fixture/auto_set_meta.c`) is the meta the set of a library
/// of the AUTO group of the fixture carries, the frames the link states included, so a rule the runtime checks at load (the facts
/// a host target states) never leaves it behind.
/// `AERIE_RECORD_PINS=1` writes the file again.
#[test]
fn the_meta_the_binding_loads_is_the_one_the_lowering_writes_for_its_dispatch_group() {
    let lowered = answer("mix_auto_set_host");
    // the link states each host unit's frame from its build answer; the fixture's entries are empty functions, whose frame is 0
    let built: Vec<String> = lowered
        .units
        .iter()
        .map(|unit| {
            format!(
                r#"{{"unit": {:?}, "target": "host", "figures": {{"stack_bytes": 0}}}}"#,
                unit.meta.name
            )
        })
        .collect();
    let answers = format!("[{}]", lowered.to_json());
    let folded =
        aerie_lowering::tool::with_host_stacks(&format!("[{}]", built.join(",")), &answers)
            .unwrap();
    let folded = codec::json::parse(&folded).unwrap();
    let units = folded.arr()[0].get("units").unwrap().arr();
    let metas: Vec<String> = units
        .iter()
        .map(|u| toolkit::wire::render(u.get("meta").unwrap()))
        .collect();
    let input = format!(
        r#"{{"units": [{}], "answers": [{}]}}"#,
        metas.join(","),
        units.len()
    );
    let set = aerie_lowering::lower::set_text(&input).unwrap();
    // the set opens with the layout exports its compile derives, which the binding's test states itself; the meta follows them
    let meta_at = set
        .find("/* The meta of a unit library")
        .expect("the set's meta");
    let found = set[meta_at..].to_string();
    let path = format!(
        "{}/../binding/fixture/auto_set_meta.c",
        env!("CARGO_MANIFEST_DIR")
    );
    if std::env::var_os("AERIE_RECORD_PINS").is_some() {
        std::fs::write(&path, &found).unwrap();
        return;
    }
    let held = std::fs::read_to_string(&path).expect("the fixture");
    assert!(
        held == found,
        "the fixture is not what the lowering writes: run the replay tests with AERIE_RECORD_PINS=1 and test the binding again"
    );
}
