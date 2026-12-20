//! The build asks of the merged answer and the request members that feed them: the derivative the kernel is, the planes it reads
//! first, the lanes of a fused entry and what each build copies from the request. The merge states one build per unit with texts
//! and per step of the plan, in the plan's order, each with the ask its backend's build entry takes.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod merge_input;
mod typed;
use aerie_lowering::lower::request::{BuildAsk, DerivativeTag, FusedLane, KernelAnswer};
use aerie_replay::Target;
use aether_contract::json::{Contract, Json};

/// The answers of the two libraries to the first call, the build settings stated in the request.
fn both_answers(build: &BuildAsk) -> (KernelAnswer, KernelAnswer) {
    let call = typed::calls().into_iter().next().unwrap();
    let mut lead = typed::request_for(&call, Target::Device, false);
    lead.companions = vec!["host".into()];
    lead.writers = vec![("host".into(), typed::writer_of("host"))];
    lead.build = build.clone();
    let device = typed::run(&call, &lead).unwrap();
    let mut beside = typed::request_for(&call, Target::Host, false);
    beside.peer = Some(("cuda".into(), device.peer.clone().unwrap()));
    beside.writers = vec![("cuda".into(), typed::writer_of("cuda"))];
    beside.build = build.clone();
    (device, typed::run(&call, &beside).unwrap())
}

fn member<'a>(ask: &'a Json, name: &str) -> &'a Json {
    ask.get(name)
        .unwrap_or_else(|| panic!("the ask states {name}"))
}

#[test]
fn the_merge_states_one_build_per_unit_and_step_in_the_plans_order_with_the_ask_of_its_backend() {
    let build = BuildAsk {
        defines: vec!["FAST=1".into()],
        opt_level: "O3".into(),
        block: Some(128),
    };
    let (device, host) = both_answers(&build);
    let (d, h) = (device.to_json(), host.to_json());
    for order in [["cuda", "host"], ["host", "cuda"]] {
        let merged = aerie_lowering::lower::merge(&merge_input::input(&order, &[&h, &d])).unwrap();
        let merged = KernelAnswer::from_json(&merged).unwrap();
        let with_texts = merged.units.iter().filter(|u| !u.texts.is_empty()).count();
        assert_eq!(merged.builds.len(), with_texts * order.len());
        for (at, call) in merged.builds.iter().enumerate() {
            let step = order[at % order.len()];
            assert_eq!(call.aerie, format!("lib_{step}"));
            assert_eq!(call.backend, format!("lib-{step}"), "the word a user reads");
            assert_eq!(member(&call.ask, "key").str(), Some(step));
            assert_eq!(member(&call.ask, "opt_level").str(), Some("O3"));
            assert_eq!(member(&call.ask, "block").int(), Some(128));
            let defines: Vec<&str> = member(&call.ask, "defines")
                .arr()
                .iter()
                .filter_map(Json::str)
                .collect();
            assert_eq!(defines[0], "FAST=1", "the request's defines come first");
            assert!(member(&call.ask, "machine")
                .str()
                .is_some_and(|m| !m.is_empty()));
            assert_eq!(member(&call.ask, "name").str(), Some(call.unit.as_str()));
        }
        assert!(merged.machine.is_none() && merged.peer.is_none());
    }
}

#[test]
fn a_unit_with_an_address_of_eight_bytes_has_the_define_that_states_it_in_every_ask() {
    let (mut device, mut host) = both_answers(&BuildAsk::default());
    for answer in [&mut device, &mut host] {
        for unit in &mut answer.units {
            unit.meta.address_bytes = 8;
            unit.description = None;
        }
    }
    let input = merge_input::input(&["cuda", "host"], &[&device.to_json(), &host.to_json()]);
    let merged = KernelAnswer::from_json(&aerie_lowering::lower::merge(&input).unwrap()).unwrap();
    assert_ne!(merged.builds.len(), 0);
    for call in &merged.builds {
        let defines: Vec<&str> = member(&call.ask, "defines")
            .arr()
            .iter()
            .filter_map(Json::str)
            .collect();
        assert!(defines.contains(&"RAPTOR_ADDRESS_BITS=64"), "{defines:?}");
    }
}

#[test]
fn a_merge_that_cannot_make_its_builds_is_refused_by_name() {
    let (device, host) = both_answers(&BuildAsk::default());
    let order = ["cuda", "host"];
    let refused = |a: &KernelAnswer, b: &KernelAnswer| {
        aerie_lowering::lower::merge(&merge_input::input(&order, &[&a.to_json(), &b.to_json()]))
            .unwrap_err()
            .reason
    };
    let mut nameless = host.clone();
    nameless.machine = None;
    let why = refused(&device, &nameless);
    assert!(
        why.contains("\"host\"") && why.contains("no machine"),
        "{why}"
    );
    let mut other = host.clone();
    other.build.opt_level = "O1".into();
    let why = refused(&device, &other);
    assert!(why.contains("different build settings"), "{why}");
}

#[test]
fn the_members_a_request_states_for_the_binder_and_the_build_read_back_and_hostile_ones_are_refused_by_name(
) {
    let call = typed::calls().into_iter().next().unwrap();
    let mut request = typed::request_for(&call, Target::Host, false);
    request.derivative = Some(DerivativeTag {
        kind: "Vjp".into(),
        wrt: vec!["x".into()],
        primal: "k".into(),
        primal_unit: Some("ab".repeat(32)),
        jump: None,
        steps_reverse: None,
    });
    request.reads_first = vec!["a".into(), "b".into()];
    request.lanes = vec![FusedLane {
        name: "l".into(),
        slots: vec![("plane_in".into(), "x".into())],
        digest: "0".repeat(64),
    }];
    request.build = BuildAsk {
        defines: vec!["A".into()],
        opt_level: "O2".into(),
        block: Some(64),
    };
    // the facts answer is no member of the request: the door derives it from the machine
    request.facts = String::new();
    let text = request.to_json();
    assert_eq!(
        aerie_lowering::lower::request::KernelRequest::from_json(&text).unwrap(),
        request
    );
    let refused = |name: &str, value: &str| {
        typed::lowered_after(&call, &|members| {
            members.retain(|(n, _)| n != name);
            members.push((
                name.to_string(),
                aether_contract::json::Contract::parse(value).unwrap().0,
            ));
        })
        .unwrap_err()
    };
    for (name, value, why) in [
        (
            "derivative",
            r#"{"kind":"Hvp","wrt":[],"primal":"k"}"#,
            "Hvp",
        ),
        (
            "derivative",
            r#"{"kind":"Vjp","wrt":[],"primal":"k","primal_unit":"xyz"}"#,
            "64 hex",
        ),
        ("derivative", r#"{"kind":"Vjp","wrt":[]}"#, "primal"),
        (
            "derivative",
            r#"{"kind":"Vjp","wrt":[],"primal":"k","extra":1}"#,
            "extra",
        ),
        ("derivative", "[]", "not an object"),
        ("reads_first", r#"["b","a"]"#, "not sorted"),
        ("reads_first", r#"["a","a"]"#, "not sorted"),
        ("reads_first", "3", "not a list"),
        (
            "lanes",
            r#"[{"name":"l","slots":[["x"]],"digest":"00"}]"#,
            "64 hex",
        ),
        (
            "lanes",
            r#"[{"name":"l","slots":[["x"]],"digest":""}]"#,
            "64 hex",
        ),
        ("lanes", r#"[{"name":"l"}]"#, "missing"),
        ("build", r#"{"block":0}"#, "threads"),
        ("build", r#"{"block":"8"}"#, "threads"),
        ("build", r#"{"defines":"A"}"#, "not a list"),
        ("build", r#"{"flags":[]}"#, "flags"),
    ] {
        let found = refused(name, value);
        assert!(found.contains(why), "{name} {value}: {found}");
    }
}

#[test]
fn a_define_that_sets_the_address_width_is_refused_by_name_and_a_near_miss_is_not() {
    let call = typed::calls().into_iter().next().unwrap();
    let with = |define: &str| {
        typed::lowered_after(&call, &|members| {
            let build = format!("{{\"defines\":[\"{define}\"]}}");
            members.push(("build".to_string(), Contract::parse(&build).unwrap().0));
        })
    };
    for define in [
        "RAPTOR_ADDRESS_BITS=64",
        "RAPTOR_ADDRESS_BITS",
        "-DRAPTOR_ADDRESS_BITS=32",
    ] {
        let why = with(define).unwrap_err();
        assert!(
            why.contains(&format!("the define '{define}' sets the address width"))
                && why.contains("index_width=64"),
            "{define}: {why}"
        );
    }
    assert!(with("RAPTOR_ADDRESS_BITS_X=1").is_ok());
    assert!(with("MY_RAPTOR_ADDRESS_BITS").is_ok());
}

#[test]
fn a_define_that_names_no_macro_is_refused_by_name() {
    let call = typed::calls().into_iter().next().unwrap();
    for define in ["", "-D", "=1", "-D=1"] {
        let why = typed::lowered_after(&call, &|members| {
            let build = format!("{{\"defines\":[\"{define}\"]}}");
            members.push(("build".to_string(), Contract::parse(&build).unwrap().0));
        })
        .unwrap_err();
        assert!(
            why.contains(&format!("the define '{define}' names no macro")),
            "{define:?}: {why}"
        );
    }
}
