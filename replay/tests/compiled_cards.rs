//! The library's cards are compiled in: a stated card is refused by name, in a request and in a stated machine, and the answers
//! come from the compiled documents alone.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

mod typed;
use aerie_lowering::facts::CARDS_COMPILED_IN;
use aerie_lowering::lower::request::KernelRequest;
use aerie_replay::Target;
use aether_contract::refuse::RefusalKind;

/// Oracle: the refusal text the specification gives for a stated card.
const REFUSAL: &str = "the library's cards are compiled in; a stated card is not taken";

#[test]
fn the_refusal_of_a_stated_card_is_the_text_the_specification_gives() {
    assert_eq!(CARDS_COMPILED_IN, REFUSAL);
}

#[test]
fn a_request_that_states_cards_is_refused_by_name_for_every_kernel_of_the_fixture() {
    for call in typed::calls() {
        let target = Target::Host;
        let good = typed::request_for(&call, target, false).to_json();
        let stated = good.replacen('{', "{\"cards\": {\"build.json\": \"{}\"}, ", 1);
        let why = KernelRequest::from_json(&stated).unwrap_err();
        assert!(
            why.reason.contains(REFUSAL),
            "{}: {}",
            call.name,
            why.reason
        );
        assert_eq!(why.kind, RefusalKind::BadRequest, "{}", call.name);
    }
}

#[test]
fn a_stated_machine_that_states_cards_is_refused_by_name_for_both_libraries() {
    let probe = aerie_cpu_lib::host_state::probe();
    for target in ["host", "cuda"] {
        let stated = r#"{"cards": {"build.json": "{}"}}"#;
        let why = aerie_replay::answer_named(target, "x || y || 0", &probe, stated).unwrap_err();
        let why = why.refusal();
        assert!(why.reason.contains(REFUSAL), "{target}: {}", why.reason);
        assert_eq!(why.kind, RefusalKind::BadRequest, "{target}");
    }
}

#[test]
fn a_document_the_library_does_not_hold_is_refused_by_name() {
    let why = aerie_replay::shipped_card_named("nonsense.json")
        .unwrap_err()
        .refusal();
    assert!(why.reason.contains("nonsense.json"), "{}", why.reason);
    assert_eq!(why.kind, RefusalKind::BadRequest);
}

#[test]
fn every_document_of_both_libraries_is_compiled_in_with_the_text_of_its_file() {
    for (folder, documents) in [
        ("../backends/cpu/facts", aerie_cpu_lib::DOCUMENTS),
        ("../backends/cuda/facts", aerie_cuda_lib::DOCUMENTS),
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(folder);
        let mut files: Vec<String> = std::fs::read_dir(&path)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| {
                std::path::Path::new(name)
                    .extension()
                    .is_some_and(|ext| ext == "json")
            })
            .collect();
        files.sort();
        let held: Vec<&str> = documents.iter().map(|(name, _)| *name).collect();
        assert_eq!(held, files, "{folder}");
        for (name, text) in documents {
            assert_eq!(
                &std::fs::read_to_string(path.join(name)).unwrap(),
                text,
                "{name}"
            );
        }
    }
}
