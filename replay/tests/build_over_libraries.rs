//! A build over the host and the device library: the device library leads and states a record, the host library lowers to it, and
//! `merge` joins the two answers. A library's texts do not change with the other's presence, a companion refuses a cut it cannot
//! meet, the answer states the steps table and the dispatch costs of its target, a reserved kernel name is refused, and an emulated
//! device kernel lowers by the correction planes its declaration states.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod fakes;
mod merge_input;
use aerie_lowering::backend::Backend;
use aerie_lowering::lower::request::{KernelAnswer, KernelRequest, SampleAxis};
use aerie_lowering::tool;
use aerie_replay::Target;
use aether_contract::json::Contract;
use codec::json::{self, J};
use fakes::{script, store};
use raptor_ir::door::{rx_ctx_free, rx_ctx_new, RX_OK};
use raptor_ir::dump::rx_load;
use raptor_ir::record::Ctx;

/// The device compiler identity the device facts are asked with.
const DEVICE_COMPILER: &str =
    "/usr/local/cuda/bin/nvcc || Cuda compilation tools, release 12.6, V12.6.77 || 0";
/// The host compiler identity the host facts are asked with.
const HOST_COMPILER: &str = "/usr/bin/c++ || Apple clang version 21.0.0 || 0";

/// A fresh context holding the nodes of the dump `text`, and the handle of the node loaded last (the sink of a kernel written as
/// one statement).
fn kernel_dumped(text: &str) -> (*mut Ctx, u32, Vec<u32>) {
    let ctx = rx_ctx_new();
    // SAFETY: `ctx` is the live context just made.
    assert_eq!(
        unsafe { raptor_wings::declare::rw_declare_kinds(ctx) },
        RX_OK
    );
    let (mut handles, mut n) = (vec![0u32; 4096], 0usize);
    // SAFETY: `ctx` is live; the text and the buffer outlive the call.
    let status = unsafe {
        rx_load(
            ctx,
            text.as_ptr().cast(),
            text.len(),
            handles.as_mut_ptr(),
            handles.len(),
            &raw mut n,
        )
    };
    assert_eq!(status, RX_OK);
    handles.truncate(n);
    (ctx, handles[n - 1], handles)
}

/// The kernel `name` of the working-set oracle in a fresh context, and the handle of its first sink.
fn kernel_named(name: &str) -> (*mut Ctx, u32) {
    let oracle = json::parse(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../raptor/rs/wings/tests/data/working_set_oracle.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let case = oracle
        .get("cases")
        .unwrap()
        .arr()
        .iter()
        .find(|case| case.get("name").and_then(J::str) == Some(name))
        .unwrap();
    let (ctx, _, handles) = kernel_dumped(case.get("dump").and_then(J::str).unwrap());
    let sink = handles[case.get("sinks").unwrap().arr()[0].int() as usize];
    (ctx, sink)
}

/// A context holding the kernel `plain` of the working-set oracle, and the handle of its one sink.
fn plain_kernel() -> (*mut Ctx, u32) {
    kernel_named("plain")
}

/// The request of the kernel for one target, with the facts that target's library states.
fn request_for(target: Target, sink: u32) -> KernelRequest {
    request_over(target, "Float64", &format!("[{sink}]"), "[]", "[]")
}

/// The request of a kernel of the sinks and declared slots (JSON arrays) over the sample axes `sample_space`, built at `scalar`, for
/// one target, with the facts that target's library states.
fn request_over(
    target: Target,
    scalar: &str,
    sinks: &str,
    declared: &str,
    sample_space: &str,
) -> KernelRequest {
    let base = format!(
        r#"{{"name": "k", "precision": "{scalar}", "target": "host", "kind": {{"guard": "Default", "active_set": false, "sink": "Plain"}}, "body": {{"Plain": {{"name": "k", "sinks": {sinks}, "declared": {declared}, "exempt": []}}}}, "sample_space": {sample_space}}}"#
    );
    let mut request = KernelRequest::from_json(&base).unwrap();
    let (name, compiler, stated) = match target {
        Target::Host => ("host", HOST_COMPILER, r#"{"headers":"roots","gcc":false}"#),
        Target::Device => ("cuda", DEVICE_COMPILER, r#"{"device_release":"12.6"}"#),
    };
    let facts =
        aerie_replay::answer_named(name, compiler, &aerie_cpu_lib::host_state::probe(), stated)
            .unwrap();
    request.target = name.into();
    request.facts = facts;
    // the machine answer the door keeps beside the facts, which the merge hands on into the build asks
    request.machine = Some(
        Contract::parse(&format!(
            r#"{{"key":"replay-{target:?}","stated":{{}},"tools_absent":null}}"#
        ))
        .unwrap()
        .0,
    );
    request.image_format = (target == Target::Device).then(|| "Cubin".to_string());
    request
}

/// What the library of the request's one target answers to the request, from the data documents compiled into that library: its
/// answer text, or the status and the error text as the door gives them.
fn lowered(ctx: *mut Ctx, request: &KernelRequest) -> Result<String, String> {
    let target = match request.target.as_str() {
        "cuda" => Target::Device,
        _ => Target::Host,
    };
    let text = request.to_json();
    let done = match target {
        Target::Host => {
            aerie_lowering::lower::lower(&aerie_cpu_lib::Cpu, ctx, &text, &request.facts)
        }
        Target::Device => {
            aerie_lowering::lower::lower(&aerie_cuda_lib::Cuda, ctx, &text, &request.facts)
        }
    };
    match done {
        Ok(answer) => Ok(answer.to_json()),
        Err(refusal) => Err(format!(
            "{}|{}",
            aerie_lowering::door::status_of(refusal.kind),
            refusal.reason
        )),
    }
}

/// The device answer of a build whose companion is the host, and the host answer lowered to its record.
fn both(ctx: *mut Ctx, sink: u32) -> (String, String) {
    let lead = request_for(Target::Device, sink);
    let lead_text = lowered(ctx, &lead).unwrap();
    let record = KernelAnswer::from_json(&lead_text).unwrap().peer.unwrap();
    let mut beside = request_for(Target::Host, sink);
    beside.peer = Some(("cuda".into(), record));
    (lead_text, lowered(ctx, &beside).unwrap())
}

/// The texts of every unit of an answer, with the keys of their targets.
fn texts_of(answer: &str) -> Vec<(String, String)> {
    let parsed = KernelAnswer::from_json(answer).unwrap();
    let units = parsed.units.iter();
    units
        .flat_map(|u| u.texts.iter().map(|t| (t.key.clone(), t.text.clone())))
        .collect()
}

#[test]
fn a_library_states_the_same_texts_whether_or_not_the_other_is_in_the_build() {
    let (ctx, sink) = plain_kernel();
    let (lead, beside) = both(ctx, sink);
    let alone_device = lowered(ctx, &request_for(Target::Device, sink)).unwrap();
    let alone_host = lowered(ctx, &request_for(Target::Host, sink)).unwrap();
    assert_eq!(texts_of(&lead), texts_of(&alone_device));
    assert_eq!(texts_of(&beside), texts_of(&alone_host));
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

/// The IR document of the kernel `name` of the example C++ project of the aether checkout, raised by the cpu library's raise entry.
fn raised(name: &str) -> String {
    let project = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../aether/tests/raise/project"
    );
    let out = std::env::temp_dir().join(format!("aerie_raised_{}", std::process::id()));
    let request = format!(
        r#"{{"entry": "{project}/physics/kernels.cpp", "kernels": ["{name}"], "roots": ["{project}/physics", "{project}/numerics"],
            "include": ["{project}/physics/include", "{project}/numerics/include"], "out": "{}"}}"#,
        out.display()
    );
    let table = aerie_replay::table_of(Target::Host);
    // SAFETY: the request is valid for its length and the reply is the one `ask` prepares.
    let answered = aerie_replay::ask(table, |reply| unsafe {
        (table.raise)(request.as_ptr().cast(), request.len(), reply)
    });
    assert_eq!(answered.status, RX_OK, "{}", answered.text);
    let answer = json::parse(&answered.text).unwrap();
    let kernel = &answer.get("kernels").unwrap().arr()[0];
    kernel.get("ir").and_then(J::str).unwrap().to_string()
}

/// Oracle: each library's acceptance of the request: the one document the cpu library raised is lowered from one context by the
/// cpu and by the cuda library, and each answers the texts of its units.
#[test]
fn a_kernel_raised_once_is_built_by_the_cpu_and_the_cuda_library_alike() {
    let (ctx, _, roots) = kernel_dumped(&raised("physics::drag"));
    let sinks = format!("{roots:?}");
    for target in [Target::Host, Target::Device] {
        let request = request_over(target, "Float64", &sinks, "[]", "[]");
        let answer = lowered(ctx, &request).unwrap_or_else(|why| panic!("{target:?}: {why}"));
        assert!(!texts_of(&answer).is_empty(), "{target:?}: {answer}");
    }
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

#[test]
fn the_merge_of_the_two_answers_holds_both_targets_in_the_order_of_their_ids() {
    let (ctx, sink) = plain_kernel();
    let (lead, beside) = both(ctx, sink);
    // the answers are given in the other order than the merge's
    let merged =
        aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &[&lead, &beside]))
            .unwrap();
    let answer = KernelAnswer::from_json(&merged).unwrap();
    let keys: Vec<&str> = answer.units[0]
        .texts
        .iter()
        .map(|t| t.key.as_str())
        .collect();
    assert_eq!(keys, ["cuda", "host"]);
    let meta = &answer.units[0].meta;
    let records: Vec<&str> = meta.targets.iter().map(|r| r.key.as_str()).collect();
    assert_eq!(records, ["cuda", "host"]);
    assert!(meta.targets.iter().all(|record| record.entry.is_some()));
    assert!(answer.steps_reverse.host.is_some() && answer.steps_reverse.device.is_some());
    assert!(answer.peer.is_none() && !answer.meta_source.is_empty());
    let twice =
        aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &[&lead, &lead]))
            .unwrap_err();
    assert!(
        twice.reason.contains("two answers are for the target"),
        "{}",
        twice.reason
    );
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

#[test]
fn a_companion_refuses_a_cut_it_cannot_meet_by_naming_both_cuts() {
    let (ctx, sink) = plain_kernel();
    let lead = request_for(Target::Device, sink);
    let mut record = KernelAnswer::from_json(&lowered(ctx, &lead).unwrap())
        .unwrap()
        .peer
        .unwrap();
    record.units = vec!["k".into(), "other".into()];
    let mut beside = request_for(Target::Host, sink);
    beside.peer = Some(("cuda".into(), record));
    let why = lowered(ctx, &beside).unwrap_err();
    assert!(why.contains("the cut") && why.contains("other"), "{why}");
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

/// Oracle: the card of a host states no launch cost, so the merged answer of a host-only build states the record with every
/// member unstated, and a build that has a device states the device's own.
#[test]
fn the_merged_answer_states_the_dispatch_costs_of_a_host_only_build_with_every_member_unstated() {
    let (ctx, sink) = plain_kernel();
    let host = lowered(ctx, &request_for(Target::Host, sink)).unwrap();
    let merged = aerie_lowering::lower::merge(&merge_input::input(&["host"], &[&host])).unwrap();
    let costs = KernelAnswer::from_json(&merged)
        .unwrap()
        .dispatch_costs
        .expect("the merged answer states the record");
    assert_eq!(
        (
            costs.launch_us,
            costs.plane_us_per_byte,
            costs.local_over_plane
        ),
        (None, None, None)
    );
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

/// Oracle: the shipped device documents state the launch cost 2.7 microseconds and the steps rows of width 2, and the host's own
/// documents state the host rows.
#[test]
fn each_answer_states_the_steps_table_of_its_target_and_the_device_the_dispatch_costs() {
    let (ctx, sink) = plain_kernel();
    let device =
        KernelAnswer::from_json(&lowered(ctx, &request_for(Target::Device, sink)).unwrap())
            .unwrap();
    let host =
        KernelAnswer::from_json(&lowered(ctx, &request_for(Target::Host, sink)).unwrap()).unwrap();
    let costs = device.dispatch_costs.unwrap();
    assert_eq!(
        (costs.launch_us, costs.plane_us_per_byte),
        (Some(2.7), Some(7.1e-06))
    );
    assert_eq!(device.steps_reverse.device.unwrap().widths, [2]);
    assert!(device.steps_reverse.host.is_none() && host.steps_reverse.device.is_none());
    assert!(host.steps_reverse.host.is_some() && host.dispatch_costs.is_none());
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

#[test]
fn a_kernel_named_after_a_reserved_name_is_refused_by_name() {
    let (ctx, sink) = plain_kernel();
    let mut request = request_for(Target::Host, sink);
    request.reserved_names = vec!["k".into(), "other".into()];
    let why = lowered(ctx, &request).unwrap_err();
    assert!(why.contains("\"k\"") && why.contains("reserved"), "{why}");
    request.reserved_names = vec!["other".into()];
    lowered(ctx, &request).unwrap();
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

#[test]
fn a_setting_the_target_does_not_declare_is_refused_by_name_and_the_target_that_declares_it_takes_it(
) {
    let (ctx, sink) = plain_kernel();
    let mut host = request_for(Target::Host, sink);
    host.settings.fold_rows = Some(2);
    let why = lowered(ctx, &host).unwrap_err();
    assert!(
        why.contains("\"fold_rows\"") && why.contains("declared by none"),
        "{why}"
    );
    let mut device = request_for(Target::Device, sink);
    device.settings.fold_rows = Some(2);
    lowered(ctx, &device).unwrap();
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

#[test]
fn the_fast_entry_setting_is_refused_by_the_host_card_by_name_and_taken_by_the_device_card() {
    // the host library has no fast entry points to build, so its card does not declare the setting and a host-only build is told so
    let (ctx, sink) = plain_kernel();
    let mut host = request_for(Target::Host, sink);
    host.settings.fast_entries = true;
    let why = lowered(ctx, &host).unwrap_err();
    assert!(
        why.contains("\"fast_entries\"") && why.contains("declared by none"),
        "{why}"
    );
    let mut device = request_for(Target::Device, sink);
    device.settings.fast_entries = true;
    lowered(ctx, &device).unwrap();
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

#[test]
fn a_companion_takes_a_setting_the_leader_declares_and_refuses_one_that_neither_declares() {
    let (ctx, sink) = plain_kernel();
    let mut lead = request_for(Target::Device, sink);
    lead.settings.fold_rows = Some(2);
    let record = KernelAnswer::from_json(&lowered(ctx, &lead).unwrap())
        .unwrap()
        .peer
        .unwrap();
    assert!(record.settings.contains(&"fold_rows".to_string()));
    // the host card does not name fold_rows; the leader's record does
    let mut beside = request_for(Target::Host, sink);
    beside.settings.fold_rows = Some(2);
    beside.peer = Some(("cuda".into(), record.clone()));
    lowered(ctx, &beside).unwrap();
    // a record that does not list it leaves the companion to its own card
    let mut silent = record;
    silent.settings.retain(|key| key != "fold_rows");
    beside.peer = Some(("cuda".into(), silent));
    let why = lowered(ctx, &beside).unwrap_err();
    assert!(
        why.contains("\"fold_rows\"") && why.contains("declared by none"),
        "{why}"
    );
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

/// The device answer `lead` with the define the leader states for a text that gates its fast entry points behind a macro (the plain
/// kernel's text has no gate, so its answer states none of its own).
fn with_device_define(lead: &str) -> String {
    let mut answer = KernelAnswer::from_json(lead).unwrap();
    answer.units[0]
        .defines
        .push(("cuda".into(), "HAWK_FAST_ENTRIES=1".into()));
    answer.to_json()
}

/// Oracle: the define the answer of the device library states, as the writer wrote it; a merge over answers that state it keeps it
/// for the device only and one over answers that state none has no `defines` member.
#[test]
fn a_two_library_merge_keeps_the_defines_of_the_device_and_states_none_for_the_host() {
    let (ctx, sink) = plain_kernel();
    let (lead, beside) = both(ctx, sink);
    let defines = |answer: &str| {
        KernelAnswer::from_json(answer).unwrap().units[0]
            .defines
            .clone()
    };
    let stating = with_device_define(&lead);
    assert!(
        stating.contains("\"defines\":{\"cuda\":[\"HAWK_FAST_ENTRIES=1\"]}"),
        "{stating}"
    );
    let merged =
        aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &[&stating, &beside]))
            .unwrap();
    assert_eq!(
        defines(&merged),
        [("cuda".to_string(), "HAWK_FAST_ENTRIES=1".to_string())]
    );
    let plain =
        aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &[&lead, &beside]))
            .unwrap();
    assert!(
        defines(&plain).is_empty() && !plain.contains("\"defines\":{"),
        "a unit with no define states no member"
    );
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

/// Oracle: each library's own answer. Every text with its facts (the written planes, their elements and shapes), the steps table, the
/// dispatch costs and the per-target members of the unit's meta in the merged answer are those the library of the target stated.
#[test]
fn a_merged_pair_states_each_member_of_a_target_as_the_library_of_that_target_did() {
    let (ctx, sink) = plain_kernel();
    let (lead, beside) = both(ctx, sink);
    let merged = KernelAnswer::from_json(
        &aerie_lowering::lower::merge(&merge_input::input(&["cuda", "host"], &[&lead, &beside]))
            .unwrap(),
    )
    .unwrap();
    let (device, host) = (
        KernelAnswer::from_json(&lead).unwrap(),
        KernelAnswer::from_json(&beside).unwrap(),
    );
    let of = |answer: &KernelAnswer, target: &str| {
        let texts = answer.units.iter().flat_map(|u| &u.texts);
        texts
            .filter(|t| t.key == target)
            .map(|t| format!("{t:?}"))
            .collect::<Vec<_>>()
    };
    for (alone, target) in [(&host, "host"), (&device, "cuda")] {
        assert_ne!(of(alone, target), [] as [std::string::String; 0]);
        assert_eq!(
            of(&merged, target),
            of(alone, target),
            "{target:?} texts and facts"
        );
    }
    assert_eq!(merged.dispatch_costs, device.dispatch_costs);
    assert_eq!(merged.steps_reverse.host, host.steps_reverse.host);
    assert_eq!(merged.steps_reverse.device, device.steps_reverse.device);
    let (m, d, h) = (
        &merged.units[0].meta,
        &device.units[0].meta,
        &host.units[0].meta,
    );
    assert_eq!(m.record("cuda"), d.record("cuda"));
    assert_eq!(m.record("host"), h.record("host"));
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

/// Oracle: the argv the fake device compiler recorded (a script that appends its arguments to a file). The device build request is
/// filled the way a caller fills it from the merged answer: the unit's device text and the defines the answer states for the
/// device. The plain kernel's text has no fast-entry gate and no kernel of the working-set oracle gates its entry points, so the
/// define is the injected member of `with_device_define`; the step proved is the one from the merged answer to the compile.
#[test]
fn the_device_build_request_filled_from_the_merged_answer_carries_the_define_in_the_compiler_argv()
{
    let (ctx, sink) = plain_kernel();
    let (lead, beside) = both(ctx, sink);
    let merged = aerie_lowering::lower::merge(&merge_input::input(
        &["cuda", "host"],
        &[&with_device_define(&lead), &beside],
    ))
    .unwrap();
    let answer = KernelAnswer::from_json(&merged).unwrap();
    let defines: Vec<String> = answer.units[0]
        .defines
        .iter()
        .filter(|(target, _)| target == "cuda")
        .map(|(_, define)| format!("{define:?}"))
        .collect();
    assert_eq!(defines, ["\"HAWK_FAST_ENTRIES=1\""]);
    let text = texts_of(&merged)
        .into_iter()
        .find(|(target, _)| target == "cuda")
        .unwrap()
        .1;
    let root = store("merged_define_argv");
    let tools = root.join("tools");
    let argv = tools.join("argv");
    script(
        &tools.join("nvcc"),
        &format!(
            "#!/bin/sh\ncase \"$1\" in --version) echo 'Cuda compilation tools, release 12.6, V12.6.77'; exit 0;; \
             --list-gpu-arch) printf 'compute_61\\ncompute_75\\n'; exit 0;; esac\necho \"$@\" >> {argv}\n\
             out=\"\"; prev=\"\"; for a in \"$@\"; do [ \"$prev\" = \"-o\" ] && out=\"$a\"; prev=\"$a\"; done\n\
             printf '\\177ELFimage' > \"$out\"\n",
            argv = argv.display()
        ),
    );
    script(&tools.join("host/g++"), "#!/bin/sh\necho 'g++ fake'\n");
    // the library reads the process environment once, when its tool side is first used
    std::env::set_var("HAWK_NVCC", tools.join("nvcc"));
    std::env::set_var("HAWK_NVCC_CCBIN", tools.join("host"));
    let ask = r#"{"target": "cuda", "options": {"arch": "sm_61"}, "opt_level": ""}"#;
    let machine = tool::machine(&aerie_cuda_lib::Cuda, ask).unwrap();
    let request = format!(
        r#"{{"name": "k", "text": {text:?}, "machine": {machine:?}, "defines": [{}]}}"#,
        defines.join(", ")
    );
    tool::build(&aerie_cuda_lib::Cuda, &request, &root).unwrap();
    let recorded = std::fs::read_to_string(&argv).unwrap();
    assert!(
        recorded.contains("-DHAWK_FAST_ENTRIES=1"),
        "the compiler ran with: {recorded}"
    );
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

#[test]
fn a_plane_the_request_states_a_broadcast_pattern_for_is_a_gathered_slot_with_the_full_keep_mask() {
    let (ctx, sink) = kernel_named("mv_small");
    let slot_a = |request: &KernelRequest| {
        let answer = KernelAnswer::from_json(&lowered(ctx, request).unwrap()).unwrap();
        answer.units[0]
            .meta
            .body
            .slots
            .iter()
            .find(|s| s.name == "A")
            .cloned()
            .expect("the matrix plane A")
    };
    let plain = request_for(Target::Host, sink);
    assert_eq!(slot_a(&plain).gather, None, "no pattern is stated");
    let mut stated = plain.clone();
    stated.broadcast = vec![("A".into(), vec![true])];
    let held = slot_a(&stated);
    assert_eq!(held.gather, Some(vec![true]));
    assert_ne!(
        held.flags & aerie_lowering::lower::unit_meta::SLOT_GATHER,
        0
    );
    // SAFETY: `ctx` is the live context `kernel_named` made and nothing refers to it after this.
    unsafe { rx_ctx_free(ctx) };
}

#[test]
fn no_unit_the_lowering_emits_is_gathered_without_a_keep_mask_of_one_flag_per_sample_axis() {
    // each kernel of the working-set oracle that reads a matrix plane `A`, asked with no pattern and with one flag per sample axis
    for name in ["mv_small", "solve3", "mm_rolled", "inv_det"] {
        let (ctx, sink) = kernel_named(name);
        let mut plain = request_for(Target::Host, sink);
        plain.sample_space = vec![SampleAxis {
            label: Some("a".into()),
            extent: None,
        }];
        let mut stated = plain.clone();
        stated.broadcast = vec![("A".into(), vec![true])];
        for request in [plain, stated] {
            let answer = KernelAnswer::from_json(&lowered(ctx, &request).unwrap()).unwrap();
            for unit in &answer.units {
                let axes = unit.meta.launch.sample_labels.len();
                for slot in &unit.meta.body.slots {
                    let gathered = slot.flags & aerie_lowering::lower::unit_meta::SLOT_GATHER != 0;
                    assert_eq!(gathered, slot.gather.is_some(), "{name}: {}", slot.name);
                    if let Some(mask) = &slot.gather {
                        assert_eq!(mask.len(), axes, "{name}: {}", slot.name);
                    }
                }
            }
        }
        // SAFETY: `ctx` is the live context `kernel_named` made and nothing refers to it after this.
        unsafe { rx_ctx_free(ctx) };
    }
}

/// Oracle: the requests hawk sends for three kernels over a grid of two sample axes (a: 3, b: 4), captured with their dumps in
/// `tests/data/broadcast_table_cases.json`: `bcast_two` reads a table of scalars the caller gives along `a` only (pattern
/// [true, false], payload []), `vec_two` a table of three components given the same way (payload [3]), and `shared_two` a table
/// with no pattern, one table for every sample.
#[test]
fn a_table_of_scalars_with_a_stated_pattern_and_payload_is_a_gathered_lookup_and_no_other_table_is()
{
    use aerie_lowering::lower::unit_meta::{SlotRole, SLOT_GATHER, SLOT_SHARED};
    let cases = json::parse(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/broadcast_table_cases.json"
        ))
        .unwrap(),
    )
    .unwrap();
    // `shared` declares the table shared; `stripped` takes the payload out of the request's rows
    let slot_of = |case: &str, plane: &str, shared: bool, stripped: bool| {
        let case = cases.get(case).unwrap();
        let (ctx, sink, _) = kernel_dumped(case.get("dump").and_then(J::str).unwrap());
        let mut request = request_for(Target::Host, sink);
        request.sample_space = case
            .get("sample_space")
            .unwrap()
            .arr()
            .iter()
            .map(|axis| SampleAxis {
                label: axis.get("label").and_then(J::str).map(str::to_string),
                extent: axis.get("extent").map(J::int),
            })
            .collect();
        for row in case.get("broadcast").unwrap().arr() {
            let name = row.get("plane").and_then(J::str).unwrap().to_string();
            let flags = row.get("axes").unwrap().arr();
            let flags = flags.iter().map(|f| matches!(f, J::Bool(true))).collect();
            request.broadcast.push((name.clone(), flags));
            if let (Some(payload), false) = (row.get("payload"), stripped) {
                let extents = payload.arr().iter().map(J::int).collect();
                request.table_payloads.push((name, extents));
            }
        }
        if shared {
            request.shared = vec![plane.to_string()];
        }
        let answer = KernelAnswer::from_json(&lowered(ctx, &request).unwrap()).unwrap();
        // SAFETY: `ctx` is the live context made above and nothing refers to it after this.
        unsafe { rx_ctx_free(ctx) };
        let slot = answer.units[0]
            .meta
            .body
            .slots
            .iter()
            .find(|s| s.name == plane);
        slot.cloned().unwrap_or_else(|| panic!("no slot {plane}"))
    };
    let held = slot_of("bcast_two", "x", false, false);
    assert_eq!(held.role, SlotRole::Lookup);
    assert_eq!(held.gather, Some(vec![true, false]));
    assert_ne!(held.flags & SLOT_GATHER, 0);
    assert_eq!(held.shape, [] as [i64; 0]);
    // a row with no payload, a table the caller declares shared, a table of three components, a table with no pattern and a table with an axis of its own: none gathered
    for (held, shared) in [
        (slot_of("bcast_two", "x", false, true), false),
        (slot_of("bcast_two", "x", true, false), true),
        (slot_of("vec_two", "v", false, false), false),
        (slot_of("shared_two", "table", false, false), false),
        (slot_of("own_axis_two", "t", false, false), false),
    ] {
        assert_eq!(held.gather, None, "{}", held.name);
        assert_eq!(held.flags & SLOT_GATHER, 0, "{}", held.name);
        assert_eq!(held.flags & SLOT_SHARED != 0, shared, "{}", held.name);
    }
}

/// Oracle: the forms the device library names for its artifact (the words the old shared set held); a request for the device that
/// names none or another is refused by name, and a host request has no artifact form.
#[test]
fn the_device_library_names_the_form_of_its_artifact_and_refuses_the_others() {
    let mut request = request_for(Target::Device, 0);
    for form in ["Ptx", "Cubin", "Fatbin"] {
        request.image_format = Some(form.into());
        let found = aerie_cuda_lib::Cuda.artifact_form(&request).unwrap();
        assert_eq!(found.as_deref(), Some(form));
    }
    request.image_format = Some("Elf".into());
    let why = aerie_cuda_lib::Cuda.artifact_form(&request).unwrap_err();
    assert!(
        why.reason.contains("member Elf of image_format"),
        "{}",
        why.reason
    );
    request.image_format = None;
    let why = aerie_cuda_lib::Cuda.artifact_form(&request).unwrap_err();
    assert!(
        why.reason.contains("a device target needs one"),
        "{}",
        why.reason
    );
    let host = request_for(Target::Host, 0);
    assert_eq!(aerie_cpu_lib::Cpu.artifact_form(&host).unwrap(), None);
}

/// The kernel `hawk.scatter(acc)[key] += x` with the default contract, as a front end sends it for the device: the add is
/// compensated, its correction plane `acc_c` is declared, and a zero commit at the same key binds the plane (sinks 3 and 5).
const SCATTER_DUMP: &str = "raptor.ir.dump/3
n|Leaf|int32|()|'index'|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'key'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|Op|i32|()|None|(#0,)|(('kind', 'cast'), ('literal', 'i32'))
n|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|Update|f64|()|None|(#2, #1)|(('kind', 'update'), ('role', 'plane_out'), ('name', 'acc'), ('op', 'add'), ('conflict', 'unique'), ('summation', 'compensated'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'zero'), ('axes', ()))
n|Const|f64|()|None|()|(('literal', 0.0),)
n|Update|f64|()|None|(#4, #1)|(('kind', 'update'), ('role', 'plane_out'), ('name', 'acc_c'), ('op', 'add'), ('conflict', 'unique'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'zero'), ('axes', ()))
root|#3
root|#5
";

/// The kernel `y = hawk.sum(x, over="col", contract="compensated")` over 64 columns a key: the sum over samples is compensated
/// and `y_c` is its declared correction plane (sinks 8 and 10).
const COLUMN_SUM_DUMP: &str = "raptor.ir.dump/3
n|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|SampleIndex|i32|()|None|()|()
n|RoleConst|i32|()|None|()|(('literal', 64), ('label', 'sample_key_stride'))
n|Op|i32|()|None|(#1, #2)|(('kind', 'div'), ('literal', None))
n|Leaf|i32|()|None|()|(('kind', 'nsamples'), ('role', 'nsamples'), ('name', 'n_samples'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|Const|i32|()|None|()|(('literal', 64),)
n|Op|i32|()|None|(#4, #5)|(('kind', 'div'), ('literal', None))
n|ReduceSamples|f64|()|None|(#0,)|(('op', 'sum'), ('key', #3), ('count', #6), ('contract', 'compensated'), ('kept', (('key', None),)), ('grid', (('key', None), ('col', 64))))
n|Update|f64|()|None|(#0, #3)|(('kind', 'update'), ('role', 'plane_out'), ('name', 'y'), ('op', 'add'), ('conflict', 'unique'), ('summation', 'compensated'), ('order', 'any'), ('returns_old', False), ('reduced', #7), ('edge', 'unchecked'), ('axes', (('key', None),)))
n|Const|f64|()|None|()|(('literal', 0.0),)
n|Update|f64|()|None|(#9, #3)|(('kind', 'update'), ('role', 'plane_out'), ('name', 'y_c'), ('op', 'add'), ('conflict', 'unique'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', (('key', None),)))
root|#8
root|#10
";

/// The answer of the device library, emulated, to a kernel of the dump with the correction plane `correction` of `plane`: declared
/// as the front end declares it, or left out.
fn emulated_device_answer(
    (dump, sinks, sample_space): (&str, &str, &str),
    (correction, plane, axes): (&str, &str, &str),
    declared: bool,
) -> Result<String, String> {
    let (ctx, _, _) = kernel_dumped(dump);
    let slot = format!(
        r#"[{{"role": "PlaneOut", "name": "{correction}", "dtype": "F64", "shape": [], {axes}"companion_of": "{plane}"}}]"#
    );
    let request = request_over(
        Target::Device,
        "Emulated",
        sinks,
        if declared { &slot } else { "[]" },
        sample_space,
    );
    let answer = lowered(ctx, &request);
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
    answer
}

/// Oracle: the declaration of the front end (`companion_of` on the correction plane) is the only statement of the pair. The
/// device lowers an emulated default scatter and a compensated column sum, whose accumulates it compensates, by that declaration,
/// with no stage declaring the correction plane; the same kernels with the plane left undeclared are refused by name.
#[test]
fn an_emulated_device_kernel_with_a_declared_correction_plane_lowers_and_one_without_is_refused_by_name(
) {
    let scatter = (SCATTER_DUMP, "[3, 5]", "[{}]");
    let column_sum = (
        COLUMN_SUM_DUMP,
        "[8, 10]",
        r#"[{"label": "key"}, {"label": "col", "extent": 64}]"#,
    );
    for (kernel, pair) in [
        (scatter, ("acc_c", "acc", "")),
        (column_sum, ("y_c", "y", r#""axes": [{"label": "key"}], "#)),
    ] {
        let answer =
            KernelAnswer::from_json(&emulated_device_answer(kernel, pair, true).unwrap()).unwrap();
        let slots: Vec<&str> = answer
            .units
            .iter()
            .flat_map(|unit| unit.meta.body.slots.iter().map(|slot| slot.name.as_str()))
            .collect();
        // the stages hold their compensation in the partials they fold, so no stage declares the correction plane (a slot no
        // stage writes is one the caller would have to bind), and the plane the caller binds is the corrected one
        assert!(
            slots.contains(&pair.1) && !slots.contains(&pair.0),
            "{slots:?}"
        );
        let why = emulated_device_answer(kernel, pair, false).unwrap_err();
        assert!(
            why.contains("has no correction plane")
                && why.contains(&format!("companion_of=\"{}\"", pair.1)),
            "{why}"
        );
    }
}

/// The precision ids the texts of an answer state, in the order of their units.
fn precisions_of(answer: &str) -> Vec<String> {
    let parsed = KernelAnswer::from_json(answer).unwrap();
    let units = parsed.units.iter();
    units
        .flat_map(|u| u.texts.iter().map(|t| t.precision.clone()))
        .collect()
}

/// Oracle: the member of a text that states the precision is named `precision` and holds float64, float32 or emulated; the
/// member the writers once named otherwise is not written.
#[test]
fn a_text_states_its_precision_as_float64_float32_or_emulated_and_no_member_of_another_name() {
    let (ctx, sink) = plain_kernel();
    for (scalar, word) in [("Float64", "float64"), ("Float32", "float32")] {
        let request = request_over(Target::Host, scalar, &format!("[{sink}]"), "[]", "[]");
        let answer = lowered(ctx, &request).unwrap();
        assert_eq!(precisions_of(&answer), [word], "{scalar}");
        assert!(
            answer.contains(&format!(r#""precision":"{word}""#)),
            "{answer}"
        );
        assert!(!answer.contains(r#""mode""#), "{answer}");
    }
    // SAFETY: the context is not used again.
    unsafe { rx_ctx_free(ctx) };
}

/// Oracle: an emulated build states the precision emulated.
#[test]
fn an_emulated_device_text_states_the_precision_emulated() {
    let scatter = (SCATTER_DUMP, "[3, 5]", "[{}]");
    let answer = emulated_device_answer(scatter, ("acc_c", "acc", ""), true).unwrap();
    let found = precisions_of(&answer);
    assert!(
        !found.is_empty() && found.iter().all(|word| word == "emulated"),
        "{found:?}"
    );
    assert!(!answer.contains(r#""mode""#), "{answer}");
}
