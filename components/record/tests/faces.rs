//! The C faces of the record, in a table member's form and protocol: the status returned, the answer or the refusal's
//! sentence in the reply, a code only with a refusal, a reply of another size never written.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use aerie_record::abi::{self, ObReply};
use std::ffi::{c_char, CStr, CString};

/// A reply as the loader presets it.
fn reply() -> ObReply {
    ObReply {
        struct_size: u32::try_from(std::mem::size_of::<ObReply>()).unwrap_or(0),
        n_parts: 0,
        code: std::ptr::null(),
        text: std::ptr::null(),
        len: 0,
        part_lens: [0; 4],
        keep: std::ptr::null_mut(),
    }
}

/// `(status, code, text)` of a face called with a preset reply, the reply then released.
fn answer(call: impl FnOnce(*mut ObReply) -> i32) -> (i32, String, String) {
    let mut out = reply();
    let status = call(&raw mut out);
    // SAFETY: the face wrote a NUL-terminated code and text of `len` bytes.
    let (code, text) = unsafe { (CStr::from_ptr(out.code), CStr::from_ptr(out.text)) };
    let (code, text) = (
        code.to_str().unwrap().to_string(),
        text.to_str().unwrap().to_string(),
    );
    assert_eq!(out.n_parts, 1);
    assert_eq!(out.len, text.len());
    assert_eq!(out.part_lens, [text.len(), 0, 0, 0]);
    // SAFETY: the reply was written by the face and is released once.
    unsafe { abi::orc_release(&raw mut out) };
    assert!(out.keep.is_null());
    (status, code, text)
}

/// `text` as a C string.
fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

#[test]
fn a_plan_of_two_device_rows_is_refused_with_the_record_code() {
    let roster = c(
        r#"{"aeries":[{"name":"a","shown":"a","targets":[{"request":"x","entry":"device"},{"request":"y","entry":"device"}]}]}"#,
    );
    let targets = c(r#"["x","y"]"#);
    // SAFETY: both texts are NUL-terminated and the reply is the caller's.
    let (status, code, text) =
        answer(|r| unsafe { abi::orc_plan(roster.as_ptr(), targets.as_ptr(), r) });
    assert_eq!((status, code.as_str()), (1, "bad_request"));
    assert_eq!(text, "the targets 'x' (served by 'a') and 'y' (served by 'a') both enter on the device; a build holds one device target");
}

#[test]
fn the_build_key_answers_its_record() {
    let inputs =
        c(r#"{"steps":[{"identity":"i","machine_key":"m"}],"requests":["r"],"dumps":["d"]}"#);
    // SAFETY: the text is NUL-terminated and the reply is the caller's.
    let (status, code, text) = answer(|r| unsafe { abi::orc_build_key(inputs.as_ptr(), r) });
    assert_eq!((status, code.as_str()), (0, ""));
    let key = aerie_record::key::key(inputs.to_str().unwrap()).unwrap();
    assert_eq!(text, format!(r#"{{"key":"{key}"}}"#));
}

#[test]
fn a_folder_without_a_build_is_refused_with_the_io_code() {
    let folder = common::fresh("faces");
    let path = c(folder.to_str().unwrap());
    let any = c("{}");
    // SAFETY: the text is NUL-terminated and the reply is the caller's.
    let (status, code, text) =
        answer(|r| unsafe { abi::orc_published(path.as_ptr(), any.as_ptr(), r) });
    assert_eq!((status, code.as_str()), (1, "io"));
    assert_eq!(
        text,
        format!("{}: holds no published.json", folder.display())
    );
}

#[test]
fn the_store_resets_its_root_and_refuses_another_operation_by_name() {
    let root = common::fresh("faces_store");
    std::fs::create_dir_all(root.join("builds/k")).unwrap();
    std::fs::write(
        root.join("store.json"),
        r#"{"format":"aerie-store","version":1}"#,
    )
    .unwrap();
    let (reset_op, stats_op, root_text) = (c("reset"), c("stats"), c(root.to_str().unwrap()));
    // SAFETY: the texts are NUL-terminated and the reply is the caller's.
    let (status, _, text) =
        answer(|r| unsafe { abi::orc_store(reset_op.as_ptr(), root_text.as_ptr(), r) });
    assert_eq!((status, text.as_str()), (0, r#"{"removed":["builds"]}"#));
    // SAFETY: as above.
    let (status, code, text) =
        answer(|r| unsafe { abi::orc_store(stats_op.as_ptr(), root_text.as_ptr(), r) });
    assert_eq!((status, code.as_str()), (1, "bad_request"));
    assert_eq!(text, "'stats' is not an operation of the store, which answers 'reset'; a library's counters are its state");
}

#[test]
fn a_missing_or_malformed_text_is_a_bad_argument_with_no_code() {
    // SAFETY: a NULL text is what the face is asked to refuse; the reply is the caller's.
    let (status, code, text) = answer(|r| unsafe { abi::orc_build_key(std::ptr::null(), r) });
    assert_eq!(
        (status, code.as_str(), text.as_str()),
        (2, "", "inputs is missing")
    );
    let bytes: [u8; 3] = [0xff, b'a', 0];
    let any = c("{}");
    // SAFETY: the bytes are NUL-terminated; the reply is the caller's.
    let (status, code, text) =
        answer(|r| unsafe { abi::orc_published(bytes.as_ptr().cast::<c_char>(), any.as_ptr(), r) });
    assert_eq!(
        (status, code.as_str(), text.as_str()),
        (2, "", "folder is not UTF-8")
    );
}

#[test]
fn a_reply_of_another_size_is_not_written() {
    let inputs = c(r#"{"steps":[],"requests":[],"dumps":[]}"#);
    for size in [
        0,
        8,
        u32::try_from(std::mem::size_of::<ObReply>()).unwrap() + 8,
    ] {
        let mut out = reply();
        out.struct_size = size;
        // SAFETY: the text is NUL-terminated and the reply is the caller's.
        let status = unsafe { abi::orc_build_key(inputs.as_ptr(), &raw mut out) };
        assert_eq!(status, 2);
        assert!(out.text.is_null() && out.code.is_null() && out.keep.is_null() && out.len == 0);
    }
}

/// `(status, code, text)` of `face` over each cut `text[..at]` of `text`, every cut shorter than the text.
fn every_cut(
    text: &str,
    face: impl Fn(*const c_char, *mut ObReply) -> i32,
) -> Vec<(i32, String, String)> {
    (0..text.len())
        .map(|at| {
            let cut = c(&text[..at]);
            answer(|r| face(cut.as_ptr(), r))
        })
        .collect()
}

/// Checks that every answer of `cuts` is the record's refusal with `code`, its sentence starting with `start`, never a
/// panic, and that a cut inside a document is named as the text ending early.
fn refused_by_name(cuts: &[(i32, String, String)], code: &str, start: &str) {
    for (at, (status, got_code, text)) in cuts.iter().enumerate() {
        assert_eq!(
            (*status, got_code.as_str()),
            (1, code),
            "cut at {at}: {text}"
        );
        assert!(text.starts_with(start), "cut at {at}: {text}");
    }
    assert!(
        cuts.iter()
            .any(|(_, _, text)| text.ends_with("json: the text ends early")),
        "the reader names a cut text"
    );
}

#[test]
fn a_published_record_cut_at_every_byte_is_refused_by_name_never_a_panic() {
    let folder = common::fresh("faces_cut");
    let unit = common::description("k", "base", &["host"], None);
    let record = aerie_record::store::BuildRecord {
        key: "c3".repeat(32),
        library: "bundle.so".into(),
        loads: "base".into(),
        units: vec![aerie_record::store::UnitRecord {
            name: "k".into(),
            digest: codec::sha256::hex(unit.to_json().as_bytes()),
            description: unit,
            image: None,
        }],
        files: vec![],
    }
    .to_json();
    let path = c(folder.to_str().unwrap());
    let any = c("{}");
    let cuts: Vec<_> = (0..record.len())
        .map(|at| {
            std::fs::write(folder.join("published.json"), &record[..at]).unwrap();
            // SAFETY: the text is NUL-terminated and the reply is the caller's.
            answer(|r| unsafe { abi::orc_published(path.as_ptr(), any.as_ptr(), r) })
        })
        .collect();
    let opening = format!(
        "{}: published.json is not a build record (",
        folder.display()
    );
    for (at, cut) in cuts.iter().enumerate() {
        assert_eq!((cut.0, cut.1.as_str()), (1, "io"), "cut at {at}");
        let reason = cut
            .2
            .strip_prefix(&opening)
            .and_then(|rest| rest.strip_suffix("); build again"))
            .unwrap_or_else(|| panic!("cut at {at}: {}", cut.2));
        assert!(!reason.is_empty(), "cut at {at}");
    }
    std::fs::write(folder.join("published.json"), &record).unwrap();
    // SAFETY: as above.
    assert_eq!(
        answer(|r| unsafe { abi::orc_published(path.as_ptr(), any.as_ptr(), r) }).2,
        format!(
            r#"{},"place":"{}"}}"#,
            &record[..record.len() - 1],
            folder.display()
        )
    );
}

#[test]
fn a_roster_a_target_list_and_key_inputs_cut_at_every_byte_are_refused_by_name_never_a_panic() {
    let roster =
        r#"{"aeries":[{"name":"a","shown":"a","targets":[{"request":"x","entry":"device"}]}]}"#;
    let targets = c(r#"["x"]"#);
    // SAFETY: the texts are NUL-terminated and the reply is the caller's.
    let cuts = every_cut(roster, |t, r| unsafe {
        abi::orc_plan(t, targets.as_ptr(), r)
    });
    refused_by_name(&cuts, "bad_request", "the roster cannot be read as JSON: ");
    let whole = c(roster);
    // SAFETY: as above.
    let cuts = every_cut(r#"["x","y"]"#, |t, r| unsafe {
        abi::orc_plan(whole.as_ptr(), t, r)
    });
    refused_by_name(
        &cuts,
        "bad_request",
        "the list of targets cannot be read as JSON: ",
    );
    let inputs = r#"{"steps":[{"identity":"i","machine_key":"m"}],"requests":["{\"name\":\"k\"}"],"dumps":["d"]}"#;
    // SAFETY: as above.
    let cuts = every_cut(inputs, |t, r| unsafe { abi::orc_build_key(t, r) });
    refused_by_name(
        &cuts,
        "bad_request",
        "the build key's inputs cannot be read as JSON: ",
    );
}

#[test]
fn a_published_file_that_changed_answers_the_digest_sentence_of_the_store() {
    let folder = common::fresh("faces_digest");
    std::fs::write(folder.join("lib.so"), b"library").unwrap();
    let unit = common::description("k", "base", &["host"], None);
    let record = aerie_record::store::BuildRecord {
        key: "c3".repeat(32),
        library: "lib.so".into(),
        loads: "base".into(),
        units: vec![aerie_record::store::UnitRecord {
            name: "k".into(),
            digest: codec::sha256::hex(unit.to_json().as_bytes()),
            description: unit,
            image: None,
        }],
        files: vec![("lib.so".into(), codec::sha256::hex(b"another library"))],
    };
    std::fs::write(folder.join("published.json"), record.to_json()).unwrap();
    let path = c(folder.to_str().unwrap());
    let any = c("{}");
    // SAFETY: the text is NUL-terminated and the reply is the caller's.
    let (status, code, text) =
        answer(|r| unsafe { abi::orc_published(path.as_ptr(), any.as_ptr(), r) });
    assert_eq!((status, code.as_str()), (1, "io"));
    assert_eq!(
        text,
        format!(
            "{}: lib.so does not match its digest; build again",
            folder.display()
        )
    );
}
