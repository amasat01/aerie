//! What the tests of the two libraries share: their compiled data documents. The tests link both libraries as plain
//! crates and send each request to the library of its target.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]

use aerie_lowering::aerie_h::{ObReply, ObTable};
use aerie_lowering::Backend;
use std::ffi::CStr;

/// The data documents of the cpu library.
pub const CPU_FACTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../backends/cpu/facts");
/// The data documents of the cuda library.
pub const CUDA_FACTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../backends/cuda/facts");

/// Which of the two libraries a test asks: the one that writes host functions or the one that writes device kernels. The base has
/// no such word; each library states its own target by id, and the tests choose a library here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// The library that writes host functions.
    Host,
    /// The library that writes device kernels.
    Device,
}

/// The entry table of the library that serves `target`.
#[must_use]
pub fn table_of(target: Target) -> &'static ObTable {
    match target {
        Target::Host => aerie_cpu_lib::table(),
        Target::Device => aerie_cuda_lib::table(),
    }
}

/// The documents of the library that serves `target`, compiled into it.
#[must_use]
pub fn documents_of(target: Target) -> &'static [(&'static str, &'static str)] {
    match target {
        Target::Host => aerie_cpu_lib::DOCUMENTS,
        Target::Device => aerie_cuda_lib::DOCUMENTS,
    }
}

/// The documents of both libraries in one table, made once per process.
#[must_use]
pub fn all_documents() -> &'static [(&'static str, &'static str)] {
    /// The table.
    static ALL: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        aerie_cpu_lib::DOCUMENTS
            .iter()
            .chain(aerie_cuda_lib::DOCUMENTS)
            .copied()
            .collect()
    })
}

/// The documents `base` with the text of the document `name` replaced by `text`: how a test gives a reader a document of another
/// content. Kept for the life of the process.
///
/// # Panics
/// Panics when `base` holds no document `name`.
#[must_use]
pub fn with_document(
    base: &[(&'static str, &'static str)],
    name: &str,
    text: String,
) -> &'static [(&'static str, &'static str)] {
    assert!(
        base.iter().any(|(held, _)| *held == name),
        "no document {name}"
    );
    let text: &'static str = Box::leak(text.into_boxed_str());
    let documents: Vec<(&'static str, &'static str)> = base
        .iter()
        .map(|(held, own)| (*held, if *held == name { text } else { *own }))
        .collect();
    Box::leak(documents.into_boxed_slice())
}

/// The text of the document `name` of the table `base`.
///
/// # Panics
/// Panics when `base` holds no document `name`.
#[must_use]
pub fn text_of(base: &[(&'static str, &'static str)], name: &str) -> &'static str {
    base.iter()
        .find_map(|(held, text)| (*held == name).then_some(*text))
        .unwrap_or_else(|| panic!("no document {name}"))
}

/// The facts answer of the device library over the documents `documents` in place of its own.
///
/// # Errors
/// Refuses what the libraries' facts call refuses.
pub fn answer_device_over(
    documents: &[(&str, &str)],
    compiler: &str,
    stated: &aerie_cuda_lib::device_state::Stated,
) -> Result<String, aerie_lowering::facts::Failed> {
    aerie_lowering::facts::answer_over(
        &aerie_lowering::facts::CardSet::new(documents),
        &aerie_cuda_lib::Cuda,
        compiler,
        &(),
        stated,
    )
}

/// The facts answer of the library that serves the target named `host` or `cuda` for the stated machine record `stated`; a record
/// that states `cards` and any other name are refused. The device library has no probe, so `probe` is the host's alone.
///
/// # Errors
/// Refuses what the libraries' facts call refuses.
pub fn answer_named(
    target: &str,
    compiler: &str,
    probe: &aerie_cpu_lib::host_state::Probe,
    stated: &str,
) -> Result<String, aerie_lowering::facts::Failed> {
    use aerie_lowering::facts::{answer, stated_record, Failed};
    let record = stated_record(stated)?;
    match target {
        "host" => {
            let stated = aerie_cpu_lib::host_state::read_stated(&record)?;
            answer(&aerie_cpu_lib::Cpu, compiler, probe, &stated)
        }
        "cuda" => {
            let stated = aerie_cuda_lib::device_state::read_stated(&record)?;
            answer(&aerie_cuda_lib::Cuda, compiler, &(), &stated)
        }
        other => Err(Failed::Bad(format!("no facts for the target {other}"))),
    }
}

/// The facts answer of the host library for a compiler identity, the probe and the stated machine.
///
/// # Errors
/// Refuses what the libraries' facts call refuses.
pub fn answer_host(
    compiler: &str,
    probe: &aerie_cpu_lib::host_state::Probe,
    stated: &aerie_cpu_lib::host_state::Stated,
) -> Result<String, aerie_lowering::facts::Failed> {
    aerie_lowering::facts::answer(&aerie_cpu_lib::Cpu, compiler, probe, stated)
}

/// The facts answer of the host library over the documents `documents` in place of its own.
///
/// # Errors
/// Refuses what the libraries' facts call refuses.
pub fn answer_host_over(
    documents: &[(&str, &str)],
    compiler: &str,
    probe: &aerie_cpu_lib::host_state::Probe,
    stated: &aerie_cpu_lib::host_state::Stated,
) -> Result<String, aerie_lowering::facts::Failed> {
    aerie_lowering::facts::answer_over(
        &aerie_lowering::facts::CardSet::new(documents),
        &aerie_cpu_lib::Cpu,
        compiler,
        probe,
        stated,
    )
}

/// The stated host machine of the JSON record `text`, as a caller of the facts entry states it.
///
/// # Errors
/// Refuses what the libraries' facts call refuses.
pub fn host_stated(
    text: &str,
) -> Result<aerie_cpu_lib::host_state::Stated, aerie_lowering::facts::Failed> {
    let record = aerie_lowering::facts::stated_record(text)?;
    aerie_cpu_lib::host_state::read_stated(&record)
}

/// The stated device machine of the JSON record `text`, as a caller of the facts entry states it.
///
/// # Errors
/// Refuses what the libraries' facts call refuses.
pub fn device_stated(
    text: &str,
) -> Result<aerie_cuda_lib::device_state::Stated, aerie_lowering::facts::Failed> {
    let record = aerie_lowering::facts::stated_record(text)?;
    aerie_cuda_lib::device_state::read_stated(&record)
}

/// The facts answer of the device library for a compiler identity and the stated machine.
///
/// # Errors
/// Refuses what the libraries' facts call refuses.
pub fn answer_device(
    compiler: &str,
    stated: &aerie_cuda_lib::device_state::Stated,
) -> Result<String, aerie_lowering::facts::Failed> {
    aerie_lowering::facts::answer(&aerie_cuda_lib::Cuda, compiler, &(), stated)
}

/// The text of the document `name`, from the library that holds it.
///
/// # Errors
/// Refuses what the libraries' facts call refuses.
pub fn shipped_card_named(name: &str) -> Result<String, aerie_lowering::facts::Failed> {
    use aerie_lowering::facts::shipped_card;
    if aerie_cuda_lib::Cuda
        .documents()
        .iter()
        .any(|(held, _)| *held == name)
    {
        shipped_card(&aerie_cuda_lib::Cuda, name)
    } else {
        shipped_card(&aerie_cpu_lib::Cpu, name)
    }
}

/// What one member of a table answered, read as the loader reads a reply.
#[derive(Debug)]
pub struct Answered {
    /// The status the member returned.
    pub status: i32,
    /// The reply's text: the answer, or the refusal's message without its step.
    pub text: String,
    /// The reply's code, "" for none.
    pub code: String,
    /// The length of each part of the text.
    pub part_lens: Vec<usize>,
}

/// Calls one member of `table` that writes a reply, with a reply prepared as the loader prepares it, reads the reply and hands
/// it to the table's `release`.
///
/// # Panics
/// When the member writes no text, or a text or code that is not UTF-8: each breaks the door's reply.
pub fn ask(table: &ObTable, member: impl FnOnce(*mut ObReply) -> i32) -> Answered {
    let mut reply = ObReply {
        struct_size: u32::try_from(std::mem::size_of::<ObReply>()).unwrap(),
        n_parts: 0,
        code: std::ptr::null(),
        text: std::ptr::null(),
        len: 0,
        part_lens: [0; 4],
        keep: std::ptr::null_mut(),
    };
    let status = member(&raw mut reply);
    assert!(
        !reply.text.is_null(),
        "a member wrote no text (status {status})"
    );
    // SAFETY: the member wrote `len` bytes and a NUL at `text`, and a static code or NULL.
    let (text, code) = unsafe {
        (
            String::from_utf8(
                std::slice::from_raw_parts(reply.text.cast::<u8>(), reply.len).to_vec(),
            )
            .unwrap(),
            if reply.code.is_null() {
                String::new()
            } else {
                CStr::from_ptr(reply.code).to_str().unwrap().to_string()
            },
        )
    };
    let n_parts = usize::try_from(reply.n_parts).unwrap();
    let part_lens = reply.part_lens[..n_parts].to_vec();
    // SAFETY: the reply was written by this table and is released once.
    unsafe { (table.release)(&raw mut reply) };
    Answered {
        status,
        text,
        code,
        part_lens,
    }
}
