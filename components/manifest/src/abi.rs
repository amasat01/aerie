//! The C face of the crate: the functions the binding's loader answers its entries without a library with, each in the form
//! and protocol of a table member that writes a reply (`contract/aerie.h`): the status is returned; a reply of another size is
//! not written and is a bad argument; the answer, or the refusal's sentence without its step, is written once into bytes the
//! reply keeps until [`omf_release`]. A text that is not UTF-8 is a bad argument; a refusal of the manifest is `RX_REFUSED`
//! with the code `bad_request` (a text the manifest will not take).
use std::ffi::{c_char, CStr};

use crate::{roster, target};

pub use aerie_record::abi::ObReply;

/// The door's status for an answer.
const OK: i32 = 0;
/// The door's status for a refusal of a well-formed call.
const REFUSED: i32 = 1;
/// The door's status for a call that breaks the door's form.
const BADARG: i32 = 2;

/// The text of the C string `text`.
///
/// # Safety
/// `text` is NULL or a NUL-terminated string that stays valid for the call.
unsafe fn read<'a>(text: *const c_char, what: &str) -> Result<&'a str, (i32, String)> {
    if text.is_null() {
        return Err((BADARG, format!("{what} is missing")));
    }
    // SAFETY: as the caller states.
    unsafe { CStr::from_ptr(text) }
        .to_str()
        .map_err(|_| (BADARG, format!("{what} is not UTF-8")))
}

/// Writes the answer or the refusal into `reply` and returns the status.
///
/// # Safety
/// `reply` is NULL or points at a reply the caller owns for the call.
unsafe fn write(reply: *mut ObReply, answer: Result<String, (i32, String)>) -> i32 {
    // SAFETY: as the caller states.
    let Some(reply) = (unsafe { reply.as_mut() }) else {
        return BADARG;
    };
    if reply.struct_size as usize != std::mem::size_of::<ObReply>() {
        return BADARG;
    }
    let (status, code, text) = match answer {
        Ok(text) => (OK, c"", text),
        Err((REFUSED, text)) => (REFUSED, c"bad_request", text),
        Err((status, text)) => (status, c"", text),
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

/// A refusal of the manifest: the sentence is the message.
fn refused(sentence: String) -> (i32, String) {
    (REFUSED, sentence)
}

/// Frees the bytes a reply of this face holds.
///
/// # Safety
/// `reply` is NULL or a reply one of the functions below wrote and nobody released.
#[no_mangle]
pub unsafe extern "C" fn omf_release(reply: *mut ObReply) {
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

/// The canonical spelling of the target name `name` ([`target::canonical`]).
///
/// # Safety
/// `name` is NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn omf_target_id(name: *const c_char, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        write(
            reply,
            read(name, "name").and_then(|n| target::canonical(n).map_err(refused)),
        )
    }
}

/// The roster of a JSON list of folders ([`roster::of_folders`]).
///
/// # Safety
/// `folders` is NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn omf_roster(folders: *const c_char, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        write(
            reply,
            read(folders, "folders").and_then(|f| roster::of_folders(f).map_err(refused)),
        )
    }
}

/// The backend that serves a target, over a roster ([`roster::serving`]).
///
/// # Safety
/// `roster` and `target` are NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn omf_serving(
    roster: *const c_char,
    target: *const c_char,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    let answer =
        unsafe { read(roster, "roster").and_then(|r| read(target, "target").map(|t| (r, t))) }
            .and_then(|(r, t)| roster::serving(r, t).map_err(refused));
    // SAFETY: as the caller states.
    unsafe { write(reply, answer) }
}

/// The word a user reads for the backend named `name` ([`crate::target::shown`]).
///
/// # Safety
/// `name` is NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn omf_shown(name: *const c_char, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    let answer = unsafe { read(name, "name") }.map(crate::target::shown);
    // SAFETY: as the caller states.
    unsafe { write(reply, answer) }
}

/// The name the manifest of the backend folder `folder` states ([`crate::manifest::read`]): the loader opens
/// `libaerie_<name>` in that folder.
///
/// # Safety
/// `folder` is NULL or NUL-terminated; `reply` is NULL or a reply the caller owns.
#[no_mangle]
pub unsafe extern "C" fn omf_name(folder: *const c_char, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    let answer = unsafe { read(folder, "folder") }.and_then(|f| {
        let manifest = crate::manifest::read(std::path::Path::new(f)).map_err(refused)?;
        let name = manifest.get("name").and_then(codec::json::J::str);
        name.map(str::to_string)
            .ok_or_else(|| refused(format!("{f}: the manifest states no name")))
    });
    // SAFETY: as the caller states.
    unsafe { write(reply, answer) }
}
