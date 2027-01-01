//! The C face of the record: the functions the binding's loader answers its record entries without a library with, each in
//! the form and protocol of a table member that writes a reply (`contract/aerie.h`): the status is returned; a reply of
//! another size is not written and is a bad argument; the answer, or the refusal's sentence without its step, is written once
//! into bytes the reply keeps until [`orc_release`]. A NULL text or one that is not UTF-8 is a bad argument with no code; a
//! refusal of the record is `RX_REFUSED` with its kind's code (`bad_request` for a text the record will not take, `io` for a
//! store whose files could not be read or written or do not match their digests). A panic inside a face answers the panic
//! status naming its step and never unwinds into the caller.
use std::ffi::{c_char, CStr};
use std::path::Path;

use crate::refusal::Refusal;
use crate::{key, plan, store};

/// The door header's layouts, written by the binding's generator (check 8): the one copy every crate of the library uses.
#[allow(dead_code, reason = "the generated file holds every layout of the door; this face writes the reply alone")]
#[rustfmt::skip]
pub mod aerie_h;
pub use aerie_h::ObReply;

// SAFETY: the table holds function pointers and pointers to static texts, none of which is ever written.
unsafe impl Sync for aerie_h::ObTable {}
// SAFETY: as above, nothing in the table is tied to the thread that made it.
unsafe impl Send for aerie_h::ObTable {}

/// The door's status for an answer.
const OK: i32 = 0;
/// The door's status for a refusal of a well-formed call.
const REFUSED: i32 = 1;
/// The door's status for a call that breaks the door's form.
const BADARG: i32 = 2;
/// The door's status for a panic inside the call.
const PANIC: i32 = 3;

/// How a face call ends: its answer, a refusal of the record, or a bad argument with its sentence.
enum Outcome {
    /// The answer's text.
    Answer(String),
    /// A step of the record declined.
    Refused(Refusal),
    /// The call broke the door's form.
    BadArgument(String),
    /// The call panicked; the text names the step.
    Panic(String),
}

/// The outcome of `call`, or the panic of the step `step` when it panics: no unwind crosses the C face.
fn guarded(step: &str, call: impl FnOnce() -> Outcome) -> Outcome {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
        .unwrap_or_else(|_| Outcome::Panic(format!("panic in {step}")))
}

impl From<Result<String, Refusal>> for Outcome {
    fn from(result: Result<String, Refusal>) -> Self {
        match result {
            Ok(text) => Outcome::Answer(text),
            Err(why) => Outcome::Refused(why),
        }
    }
}

/// The text of the C string `text`, or the bad argument naming `what`.
///
/// # Safety
/// `text` is NULL or a NUL-terminated string that stays valid for the call.
unsafe fn read<'a>(text: *const c_char, what: &str) -> Result<&'a str, Outcome> {
    if text.is_null() {
        return Err(Outcome::BadArgument(format!("{what} is missing")));
    }
    // SAFETY: as the caller states.
    unsafe { CStr::from_ptr(text) }
        .to_str()
        .map_err(|_| Outcome::BadArgument(format!("{what} is not UTF-8")))
}

/// Writes `outcome` into `reply` and returns the status.
///
/// # Safety
/// `reply` is NULL or points at a reply the caller owns for the call.
unsafe fn write(reply: *mut ObReply, outcome: Outcome) -> i32 {
    // SAFETY: as the caller states.
    let Some(reply) = (unsafe { reply.as_mut() }) else {
        return BADARG;
    };
    if reply.struct_size as usize != std::mem::size_of::<ObReply>() {
        return BADARG;
    }
    let (status, code, text) = match outcome {
        Outcome::Answer(text) => (OK, c"", text),
        Outcome::Refused(why) => (REFUSED, why.kind.c_code(), why.message),
        Outcome::BadArgument(text) => (BADARG, c"", text),
        Outcome::Panic(text) => (PANIC, c"", text),
    };
    let mut bytes = text.into_bytes();
    reply.len = bytes.len();
    reply.part_lens = [bytes.len(), 0, 0, 0];
    bytes.push(0);
    let kept = Box::into_raw(bytes.into_boxed_slice());
    reply.n_parts = 1;
    reply.code = code.as_ptr();
    reply.text = kept.cast::<c_char>();
    reply.keep = kept.cast();
    status
}

/// The outcome of `answer` over one argument read as text.
///
/// # Safety
/// `text` is NULL or NUL-terminated.
unsafe fn over(
    text: *const c_char,
    what: &str,
    answer: impl FnOnce(&str) -> Result<String, Refusal>,
) -> Outcome {
    // SAFETY: as the caller states.
    match unsafe { read(text, what) } {
        Ok(text) => answer(text).into(),
        Err(bad) => bad,
    }
}

/// Frees the bytes a reply of this face holds.
///
/// # Safety
/// `reply` is NULL or a reply one of the functions below wrote and nobody released.
#[no_mangle]
pub unsafe extern "C" fn orc_release(reply: *mut ObReply) {
    // SAFETY: as the caller states.
    let Some(reply) = (unsafe { reply.as_mut() }) else {
        return;
    };
    if !reply.keep.is_null() {
        let kept = std::ptr::slice_from_raw_parts_mut(reply.keep.cast::<u8>(), reply.len + 1);
        // SAFETY: `keep` is the boxed slice of `len + 1` bytes `write` made, released once.
        drop(unsafe { Box::from_raw(kept) });
        reply.keep = std::ptr::null_mut();
        reply.text = std::ptr::null();
    }
}

/// The plan of the JSON list of target ids `targets` over `roster` ([`plan::plan`]).
///
/// # Safety
/// `roster` and `targets` are NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn orc_plan(
    roster: *const c_char,
    targets: *const c_char,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    let outcome = guarded("plan", || match unsafe { read(roster, "roster") } {
        // SAFETY: as the caller states.
        Ok(roster) => unsafe { over(targets, "targets", |t| plan::plan(roster, t)) },
        Err(bad) => bad,
    });
    // SAFETY: as the caller states.
    unsafe { write(reply, outcome) }
}

/// The key of a build's inputs, answered as `{"key": <64 hex>}` ([`key::answer`]).
///
/// # Safety
/// `inputs` is NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn orc_build_key(inputs: *const c_char, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    let outcome = guarded("build_key", || unsafe {
        over(inputs, "inputs", key::answer)
    });
    // SAFETY: as the caller states.
    unsafe { write(reply, outcome) }
}

/// The record of the build `ask` names in `folder`, its files checked ([`store::published`]); `ask` is the JSON text
/// `{"key": <key>|null, "unit": <name>|null}`, at most one given.
///
/// # Safety
/// `folder` and `ask` are NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn orc_published(
    folder: *const c_char,
    ask: *const c_char,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    let outcome = guarded("published", || match unsafe { read(folder, "folder") } {
        // SAFETY: as the caller states.
        Ok(folder) => unsafe {
            over(ask, "ask", |a| {
                store::published(Path::new(folder), &store::Ask::of(a)?)
            })
        },
        Err(bad) => bad,
    });
    // SAFETY: as the caller states.
    unsafe { write(reply, outcome) }
}

/// The store operation `op` over `root`: `reset` ([`store::reset`]) is the one the store answers; a library's counters are
/// its own state entry.
///
/// # Safety
/// `op` and `root` are NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn orc_store(
    op: *const c_char,
    root: *const c_char,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    let outcome = guarded("store", || {
        match unsafe { read(op, "op") } {
        // SAFETY: as the caller states.
        Ok("reset") => unsafe { over(root, "root", |r| store::reset(Path::new(r))) },
        Ok(other) => Outcome::Refused(Refusal::bad_request(format!(
            "{} is not an operation of the store, which answers 'reset'; a library's counters are its state",
            crate::json::quote(other)
        ))),
        Err(bad) => bad,
    }
    });
    // SAFETY: as the caller states.
    unsafe { write(reply, outcome) }
}
