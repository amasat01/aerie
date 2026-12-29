//! A panic inside any entry of a library's table is caught at the door: the member answers the panic status with the sentence
//! `panic in <step>`, never unwinds into the loader, and writes its reply once. The backend here panics as soon as an entry asks
//! for it, so what is checked is the trampoline every member goes through.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper fails its test by panicking, as a test function does"
)]
#![allow(
    dead_code,
    reason = "the helper modules are shared by the test files, and each file uses a part of them"
)]

use aerie_lowering::aerie_h::ObReply;
use aerie_lowering::backend::Writer;
use aerie_lowering::door::table;
use aerie_lowering::facts::{CardSet, Failed};
use aerie_lowering::lower::card::{SettingKind, TargetCards};
use aerie_lowering::lower::request::KernelRequest;
use aerie_lowering::Backend;
use aerie_replay::ask;
use aether_contract::json::Json;
use aether_contract::refuse::Refusal;
use std::ffi::{CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

mod common;
mod fakes;
mod typed;

/// One member of the table, called with a reply, and the step it answers for.
type Call<'a> = (&'static str, Box<dyn Fn(*mut ObReply) -> i32 + 'a>);

/// Whether the backend panics when a member makes it. Off while the table is built, which reads the backend's name.
static ARMED: AtomicBool = AtomicBool::new(false);

/// A backend that panics when an entry makes it: the one thing every entry that serves a backend does first.
struct Panicking;

impl Default for Panicking {
    fn default() -> Self {
        assert!(!ARMED.load(Ordering::SeqCst), "the backend was made");
        Panicking
    }
}

impl Backend for Panicking {
    type Probe = ();
    type Stated = ();
    fn name(&self) -> &'static CStr {
        c"panicking"
    }
    fn abi(&self) -> u32 {
        0
    }
    fn identity(&self) -> &'static str {
        ""
    }
    fn target_id(&self) -> &'static str {
        "host"
    }
    fn probe(&self) {}
    fn read_stated(&self, _record: &Json) -> Result<(), Failed> {
        unreachable!()
    }
    fn documents(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }
    fn settings(&self, _: &CardSet) -> Result<Vec<(String, SettingKind)>, Refusal> {
        unreachable!()
    }
    fn machine(&self, _: &CardSet, _: &str, (): &(), (): &()) -> Result<Json, Failed> {
        unreachable!()
    }
    fn cards(&self, _: &CardSet, _: &KernelRequest) -> Result<Box<dyn TargetCards>, Refusal> {
        unreachable!()
    }
    fn opt_levels(&self, _: &CardSet) -> Result<Vec<String>, Failed> {
        unreachable!()
    }
    fn default_opt_level(&self, _: &CardSet) -> Result<String, Failed> {
        unreachable!()
    }
    fn stated_machine(&self, _: &CardSet, _: &Json) -> Result<(String, String), Failed> {
        unreachable!()
    }
    fn build_unit(&self, _: &Json, _: &Json, _: &Path) -> Result<String, toolkit::Refusal> {
        unreachable!()
    }
    fn link(&self, _: &str, _: &str, _: &str, _: &Path) -> Result<String, toolkit::Refusal> {
        unreachable!()
    }
    fn format(&self) -> &'static str {
        "host"
    }
    fn writer(&self) -> Writer {
        unreachable!()
    }
    fn raise(&self, _: &str) -> Result<String, toolkit::Refusal> {
        unreachable!()
    }
    fn toolkit(&self) -> Result<&'static toolkit::Toolkit, toolkit::Refusal> {
        unreachable!()
    }
}

#[test]
fn a_panic_in_any_entry_that_serves_a_backend_answers_the_panic_status_naming_the_step() {
    let kernel = typed::calls()
        .into_iter()
        .find(|call| call.name == "square_over_c_host")
        .expect("a kernel of the fixture");
    let lowered = typed::lowered(&kernel, false);
    let answers = CString::new(format!("[{}]", lowered.to_json())).unwrap();
    // a well-formed link ask: a build answer that states the frame of each host unit, so the link reaches the backend's own step
    let built: Vec<String> = lowered
        .units
        .iter()
        .filter(|unit| !unit.texts.is_empty())
        .map(|unit| {
            format!(
                r#"{{"unit": {:?}, "target": "host", "figures": {{"frame_bytes": 0}}}}"#,
                unit.meta.name
            )
        })
        .collect();
    let parts = CString::new(format!("[{}]", built.join(","))).unwrap();
    let t = table::<Panicking>();
    ARMED.store(true, Ordering::SeqCst);
    // SAFETY: the context is made by the table and freed below; every text is NUL-terminated; every length is 0 but the link ask's.
    let (ctx, answered) = unsafe {
        let ctx = (t.ctx_new)();
        let nothing = c"".as_ptr();
        let answered = [
            ("render", ask(&t, |r| (t.render)(ctx, 0, nothing, 0, r))),
            (
                "facts",
                ask(&t, |r| {
                    (t.facts)(c"host".as_ptr(), c"c".as_ptr(), std::ptr::null(), r)
                }),
            ),
            ("lower", ask(&t, |r| (t.lower)(ctx, nothing, 0, r))),
            ("card", ask(&t, |r| (t.card)(c"build.json".as_ptr(), r))),
            ("machine", ask(&t, |r| (t.machine)(c"{}".as_ptr(), r))),
            ("build", ask(&t, |r| (t.build)(nothing, 0, nothing, r))),
            (
                "link",
                ask(&t, |r| {
                    (t.link)(
                        parts.as_ptr(),
                        parts.as_bytes().len(),
                        answers.as_ptr(),
                        answers.as_bytes().len(),
                        c"n".as_ptr(),
                        nothing,
                        r,
                    )
                }),
            ),
            ("state", ask(&t, |r| (t.state)(nothing, r))),
            ("raise", ask(&t, |r| (t.raise)(c"{}".as_ptr(), 2, r))),
        ];
        (ctx, answered)
    };
    ARMED.store(false, Ordering::SeqCst);
    // SAFETY: the context came from this table's `ctx_new` and is freed once.
    unsafe { (t.ctx_free)(ctx) };
    for (step, answered) in answered {
        assert_eq!(answered.status, 4, "{step}");
        assert_eq!(answered.text, format!("panic in {step}"), "{step}");
        assert_eq!(answered.code, "", "{step}");
        assert_eq!(answered.part_lens, [answered.text.len()], "{step}");
    }
}

#[test]
fn every_entry_that_writes_a_reply_refuses_a_reply_of_another_size_and_writes_nothing() {
    let t = table::<Panicking>();
    let size = u32::try_from(std::mem::size_of::<ObReply>()).unwrap() - 8;
    let nothing = c"".as_ptr();
    // SAFETY: the context is made by the table and freed below; every text is NUL-terminated and every length is 0; a member
    // that reads a reply of another size writes nothing, so the reply stays as made.
    let statuses = unsafe {
        let ctx = (t.ctx_new)();
        let mut calls: Vec<Call> = vec![
            ("render", Box::new(|r| (t.render)(ctx, 0, nothing, 0, r))),
            (
                "facts",
                Box::new(|r| (t.facts)(nothing, nothing, nothing, r)),
            ),
            ("lower", Box::new(|r| (t.lower)(ctx, nothing, 0, r))),
            ("card", Box::new(|r| (t.card)(nothing, r))),
            ("machine", Box::new(|r| (t.machine)(nothing, r))),
            ("build", Box::new(|r| (t.build)(nothing, 0, nothing, r))),
            (
                "link",
                Box::new(|r| (t.link)(nothing, 0, nothing, 0, nothing, nothing, r)),
            ),
            ("state", Box::new(|r| (t.state)(nothing, r))),
            ("merge", Box::new(|r| (t.merge)(nothing, 0, r))),
            ("raise", Box::new(|r| (t.raise)(nothing, 0, r))),
            (
                "author",
                Box::new(|r| (t.author)(ctx, std::ptr::null(), 0, nothing, nothing, 0, r)),
            ),
        ];
        let statuses: Vec<_> = calls
            .drain(..)
            .map(|(step, call)| {
                let mut reply = ObReply {
                    struct_size: size,
                    n_parts: 0,
                    code: std::ptr::null(),
                    text: std::ptr::null(),
                    len: 0,
                    part_lens: [0; 4],
                    keep: std::ptr::null_mut(),
                };
                let status = call(&raw mut reply);
                (step, status, reply.text.is_null() && reply.keep.is_null())
            })
            .collect();
        (t.ctx_free)(ctx);
        statuses
    };
    assert_eq!(statuses.len(), 11);
    for (step, status, untouched) in statuses {
        assert_eq!((status, untouched), (2, true), "{step}");
    }
}
