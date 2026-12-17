//! The entry table every library hands out through its one exported symbol, `aerie_v1`: loading and canonical forms go to the
//! IR core's door, rendering to the backend's writer, facts and lowering to this crate, the tool side to the toolkit. A library
//! builds its table with `table::<Backend>()`, so every library offers the same door. The types are the header's, as the
//! binding's generator writes them (`aerie_h`). Every member that writes a reply is one trampoline, [`guarded`]: it checks the
//! reply's size, catches a panic, and writes the answer or the refusal once; the library keeps nothing of a call.
use crate::aerie_h::{ObReply, ObTable, RxCtx};
use crate::backend::Backend;
use crate::{facts, lower, tool};
use aether_writers::contract::{Contract, Json};
use aether_writers::refuse::{bad, Refusal, RefusalKind};
use raptor_ir::canon::rx_canonical;
use raptor_ir::dialect::rx_declare_dialect;
use raptor_ir::door::{
    rx_ctx_free, rx_ctx_new, rx_last_code, rx_last_error, RX_BADARG, RX_OK, RX_PANIC, RX_REFUSED,
};
use raptor_ir::dump::rx_load;
use raptor_ir::record::Ctx;
use std::ffi::{c_char, c_int, CStr, CString};
use std::fmt::Write as _;

/// Why a member refused: the status, the code (a static NUL-terminated text, empty for none) and the message without the step.
struct Failure {
    /// `RX_REFUSED`, `RX_BADARG` or `RX_PANIC`.
    status: i32,
    /// The refusal's kind for `RX_REFUSED` (empty for a construct not written), empty otherwise.
    code: &'static CStr,
    /// The message the step words; the loader writes the step before it.
    message: String,
}

impl From<Refusal> for Failure {
    fn from(refusal: Refusal) -> Self {
        Failure {
            status: status_of(refusal.kind),
            code: c"",
            message: refusal.reason,
        }
    }
}

impl From<toolkit::Refusal> for Failure {
    fn from(refusal: toolkit::Refusal) -> Self {
        Failure {
            status: RX_REFUSED,
            code: code_of(refusal.kind),
            message: refusal.message,
        }
    }
}

impl From<aerie_record::refusal::Refusal> for Failure {
    fn from(refusal: aerie_record::refusal::Refusal) -> Self {
        Failure {
            status: RX_REFUSED,
            code: refusal.kind.c_code(),
            message: refusal.message,
        }
    }
}

/// The door's status for a kind of refusal: a construct not written is a refusal, a malformed request is a bad argument, and a
/// fault of the writers is the panic status (the caller treats both as a failure of the library).
#[must_use]
pub fn status_of(kind: RefusalKind) -> c_int {
    match kind {
        RefusalKind::NotWritten => RX_REFUSED,
        RefusalKind::BadRequest => RX_BADARG,
        RefusalKind::Fault => RX_PANIC,
    }
}

/// The static code of a tool-side refusal kind.
fn code_of(kind: toolkit::Kind) -> &'static CStr {
    match kind {
        toolkit::Kind::BadRequest => c"bad_request",
        toolkit::Kind::ToolAbsent => c"tool_absent",
        toolkit::Kind::OverBudget => c"over_budget",
        toolkit::Kind::TimedOut => c"timed_out",
        toolkit::Kind::OutOfMemory => c"out_of_memory",
        toolkit::Kind::ToolFailed => c"tool_failed",
        toolkit::Kind::Io => c"io",
    }
}

/// A refusal of the door's own form (a NULL or a text that is not UTF-8): a bad argument with no code.
fn badarg(message: String) -> Failure {
    Failure {
        status: RX_BADARG,
        code: c"",
        message,
    }
}

/// Writes the answer or the refusal of `call` into `reply` and returns the status, as the reply protocol of the header states:
/// a reply of another size is not written (`RX_BADARG`); a panic is `RX_PANIC` "panic in `<step>`"; the bytes live in `keep`
/// until [`release`].
///
/// # Safety
/// `reply` is NULL or points at an `ob_reply` the caller owns for the call.
unsafe fn guarded(
    step: &str,
    reply: *mut ObReply,
    call: impl FnOnce() -> Result<Vec<String>, Failure>,
) -> i32 {
    // SAFETY: the caller passes NULL or a live reply.
    let Some(reply) = (unsafe { reply.as_mut() }) else {
        return RX_BADARG;
    };
    if reply.struct_size as usize != std::mem::size_of::<ObReply>() {
        return RX_BADARG;
    }
    let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).unwrap_or_else(|_| {
        Err(Failure {
            status: RX_PANIC,
            code: c"",
            message: format!("panic in {step}"),
        })
    });
    let (status, code, parts) = match done {
        Ok(parts) => (RX_OK, c"", parts),
        Err(failure) => (failure.status, failure.code, vec![failure.message]),
    };
    let mut bytes = Vec::with_capacity(parts.iter().map(String::len).sum::<usize>() + 1);
    reply.part_lens = [0; 4];
    for (at, part) in parts.iter().enumerate().take(4) {
        reply.part_lens[at] = part.len();
        bytes.extend_from_slice(part.as_bytes());
    }
    reply.len = bytes.len();
    bytes.push(0);
    let bytes = Box::into_raw(bytes.into_boxed_slice());
    reply.n_parts = u32::try_from(parts.len().min(4)).unwrap_or(1);
    reply.code = code.as_ptr();
    reply.text = bytes.cast::<c_char>();
    reply.keep = bytes.cast();
    status
}

/// Frees the bytes a reply holds; a reply with nothing kept is left alone.
///
/// # Safety
/// `reply` is NULL or a reply [`guarded`] wrote and nobody released.
unsafe extern "C" fn release(reply: *mut ObReply) {
    // SAFETY: the caller passes NULL or a written reply.
    let Some(reply) = (unsafe { reply.as_mut() }) else {
        return;
    };
    if !reply.keep.is_null() {
        let kept = std::ptr::slice_from_raw_parts_mut(reply.keep.cast::<u8>(), reply.len + 1);
        // SAFETY: `keep` is the boxed slice of `len + 1` bytes `guarded` made, released once.
        drop(unsafe { Box::from_raw(kept) });
        reply.keep = std::ptr::null_mut();
        reply.text = std::ptr::null();
    }
}

/// A NUL-terminated text argument.
///
/// # Safety
/// `arg` is NULL or a NUL-terminated string that lives through the call.
unsafe fn text<'a>(arg: *const c_char, what: &str) -> Result<&'a str, Failure> {
    if arg.is_null() {
        return Err(badarg(format!("{what} is missing")));
    }
    // SAFETY: as the caller states.
    unsafe { CStr::from_ptr(arg) }
        .to_str()
        .map_err(|_| badarg(format!("{what} is not UTF-8")))
}

/// The `len` bytes at `arg` as text.
///
/// # Safety
/// `arg` is NULL or points at `len` readable bytes.
unsafe fn bytes<'a>(arg: *const c_char, len: usize, what: &str) -> Result<&'a str, Failure> {
    if len == 0 {
        return Ok("");
    }
    if arg.is_null() {
        return Err(badarg(format!("{what} is missing")));
    }
    // SAFETY: as the caller states.
    let raw = unsafe { std::slice::from_raw_parts(arg.cast::<u8>(), len) };
    std::str::from_utf8(raw).map_err(|_| badarg(format!("{what} is not UTF-8")))
}

/// The library's context behind the door's opaque one.
fn ctx_of(ctx: *mut RxCtx) -> *mut Ctx {
    ctx.cast()
}

/// A new context of the library: the wings' kinds are declared in it before anything else, so a rewrite can make nodes of them.
extern "C" fn ctx_new() -> *mut RxCtx {
    let ctx = rx_ctx_new();
    // SAFETY: `ctx` is not null and is the live context this function just made.
    if !ctx.is_null() && unsafe { raptor_wings::declare::rw_declare_kinds(ctx) } != RX_OK {
        // SAFETY: the context was just made and is not used again
        unsafe { rx_ctx_free(ctx) };
        return std::ptr::null_mut();
    }
    ctx.cast()
}

/// Frees a context of the library.
///
/// # Safety
/// As `rx_ctx_free`.
unsafe extern "C" fn ctx_free(ctx: *mut RxCtx) {
    // SAFETY: as the caller states.
    unsafe { rx_ctx_free(ctx_of(ctx)) }
}

/// The text of a context's last refusal.
///
/// # Safety
/// As `rx_last_error`.
unsafe extern "C" fn last_error(ctx: *const RxCtx) -> *const c_char {
    // SAFETY: as the caller states.
    unsafe { rx_last_error(ctx.cast()) }
}

/// The code of a context's last refusal.
///
/// # Safety
/// As `rx_last_code`.
unsafe extern "C" fn last_code(ctx: *const RxCtx) -> *const c_char {
    // SAFETY: as the caller states.
    unsafe { rx_last_code(ctx.cast()) }
}

/// Loads a dump of nodes into a context.
///
/// # Safety
/// As `rx_load`.
unsafe extern "C" fn load(
    ctx: *mut RxCtx,
    dump: *const c_char,
    dump_len: usize,
    roots: *mut u32,
    n_roots: usize,
    got: *mut usize,
) -> c_int {
    // SAFETY: as the caller states.
    unsafe { rx_load(ctx_of(ctx), dump, dump_len, roots, n_roots, got) }
}

/// Takes the canonical walk over sinks.
///
/// # Safety
/// As `rx_canonical`.
unsafe extern "C" fn canonical(
    ctx: *mut RxCtx,
    sinks: *const u32,
    n_sinks: usize,
    declared: *const c_char,
    force: *const c_char,
    exempt: *const c_char,
    walk: *mut u32,
) -> c_int {
    // SAFETY: as the caller states.
    unsafe { rx_canonical(ctx_of(ctx), sinks, n_sinks, declared, force, exempt, walk) }
}

/// Declares the node classes of a dialect manifest in a context.
///
/// # Safety
/// As `rx_declare_dialect`.
unsafe extern "C" fn declare(
    ctx: *mut RxCtx,
    manifest: *const c_char,
    manifest_len: usize,
    key: *const c_char,
) -> c_int {
    // SAFETY: as the caller states.
    unsafe { rx_declare_dialect(ctx_of(ctx), manifest, manifest_len, key) }
}

/// Renders the unit whose walk the context holds: text, body, entry and meta, four parts.
///
/// # Safety
/// `ctx` is a live context the loader made; `contract` holds `contract_len` bytes; `reply` as [`guarded`] takes it.
unsafe extern "C" fn render<B: Backend>(
    ctx: *mut RxCtx,
    walk: u32,
    contract: *const c_char,
    contract_len: usize,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("render", reply, || {
            let contract = bytes(contract, contract_len, "contract")?;
            let unit = (B::default().render())(ctx_of(ctx).cast(), walk, contract)?;
            Ok(vec![unit.text, unit.body, unit.entry, unit.meta.json()])
        })
    }
}

/// The facts answer for a target, a compiler identity and a stated machine (NULL: the probed one).
///
/// # Safety
/// The texts are NULL or NUL-terminated; `reply` as [`guarded`] takes it.
unsafe extern "C" fn facts<B: Backend>(
    target: *const c_char,
    compiler: *const c_char,
    stated: *const c_char,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("facts", reply, || {
            let (target, compiler) = (text(target, "target")?, text(compiler, "compiler")?);
            let backend = B::default();
            facts::serves(&backend, target).map_err(facts::Failed::refusal)?;
            let (record, docs) = if stated.is_null() {
                (Json::Obj(vec![]), vec![])
            } else {
                facts::split_stated(text(stated, "stated")?).map_err(facts::Failed::refusal)?
            };
            let stated = backend
                .read_stated(&record)
                .map_err(facts::Failed::refusal)?;
            let dir =
                facts::facts_dir(None).map_err(|reason| facts::Failed::Card(reason).refusal())?;
            let answer = facts::answer(&dir, &backend, compiler, &docs, &backend.probe(), &stated)
                .map_err(facts::Failed::refusal)?;
            Ok(vec![answer])
        })
    }
}

/// Lowers the kernel whose IR the context holds, from a request.
///
/// # Safety
/// `ctx` is a live context the loader made; `request` holds `request_len` bytes; `reply` as [`guarded`] takes it.
unsafe extern "C" fn lower<B: Backend>(
    ctx: *mut RxCtx,
    request: *const c_char,
    request_len: usize,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("lower", reply, || {
            let request = bytes(request, request_len, "request")?;
            let dir = facts::facts_dir(None).map_err(|reason| Refusal {
                kind: RefusalKind::Fault,
                reason,
            })?;
            let request = tool::with_facts(&B::default(), request)?;
            let answer = lower::lower(&B::default(), ctx_of(ctx), &request, &dir)?;
            Ok(vec![answer.to_json()])
        })
    }
}

/// The text of the data document `name` the library holds.
///
/// # Safety
/// `name` is NULL or NUL-terminated; `reply` as [`guarded`] takes it.
unsafe extern "C" fn card<B: Backend>(name: *const c_char, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("card", reply, || {
            let name = text(name, "name")?;
            let dir =
                facts::facts_dir(None).map_err(|reason| facts::Failed::Card(reason).refusal())?;
            let card =
                facts::shipped_card(&B::default(), &dir, name).map_err(facts::Failed::refusal)?;
            Ok(vec![card])
        })
    }
}

/// The machine the library's tools run on.
///
/// # Safety
/// `ask` is NULL or NUL-terminated; `reply` as [`guarded`] takes it.
unsafe extern "C" fn machine<B: Backend>(ask: *const c_char, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("machine", reply, || {
            Ok(vec![tool::machine(&B::default(), text(ask, "ask")?)?])
        })
    }
}

/// Builds one unit through the library's tool and store.
///
/// # Safety
/// `unit` holds `unit_len` bytes, `root` is NULL or NUL-terminated; `reply` as [`guarded`] takes it.
unsafe extern "C" fn build<B: Backend>(
    unit: *const c_char,
    unit_len: usize,
    root: *const c_char,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("build", reply, || {
            let (unit, root) = (bytes(unit, unit_len, "unit")?, text(root, "root")?);
            Ok(vec![tool::build(
                &B::default(),
                unit,
                std::path::Path::new(root),
            )?])
        })
    }
}

/// A JSON value written back as text.
fn json_text(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Num(n) => out.push_str(n),
        Json::Str(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    c if u32::from(c) < 0x20 => {
                        let _ = write!(out, "\\u{:04x}", u32::from(c));
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Json::Arr(items) => {
            out.push('[');
            for (at, item) in items.iter().enumerate() {
                if at > 0 {
                    out.push(',');
                }
                json_text(item, out);
            }
            out.push(']');
        }
        Json::Obj(members) => {
            out.push('{');
            for (at, (key, item)) in members.iter().enumerate() {
                if at > 0 {
                    out.push(',');
                }
                json_text(&Json::Str(key.clone()), out);
                out.push(':');
                json_text(item, out);
            }
            out.push('}');
        }
    }
}

/// The text of the set from the merged answers of its kernels, in order (a JSON list): every unit's meta, and how many units
/// each answer holds.
fn set_text_of(answers: &str) -> Result<String, Refusal> {
    let answers = Contract::parse(answers)?.0;
    let (mut metas, mut counts) = (Vec::new(), Vec::new());
    for answer in answers.arr() {
        let units = answer
            .get("units")
            .ok_or_else(|| bad("answer: an answer without units"))?
            .arr();
        counts.push(Json::Num(units.len().to_string()));
        for unit in units {
            metas.push(
                unit.get("meta")
                    .cloned()
                    .ok_or_else(|| bad("answer: a unit without meta"))?,
            );
        }
    }
    let mut input = String::new();
    json_text(
        &Json::Obj(vec![
            ("v".into(), Json::Num("1".into())),
            ("units".into(), Json::Arr(metas)),
            ("answers".into(), Json::Arr(counts)),
        ]),
        &mut input,
    );
    lower::set_text(&input)
}

/// Links the library of a set: the build answers, the merged answers of its kernels, the library's file name and the store root.
///
/// # Safety
/// `parts` and `answer` hold their lengths in bytes, `name` and `root` are NULL or NUL-terminated; `reply` as [`guarded`] takes it.
unsafe extern "C" fn link<B: Backend>(
    parts: *const c_char,
    parts_len: usize,
    answer: *const c_char,
    answer_len: usize,
    name: *const c_char,
    root: *const c_char,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("link", reply, || {
            let (parts, answer) = (
                bytes(parts, parts_len, "parts")?,
                bytes(answer, answer_len, "answer")?,
            );
            let (name, root) = (text(name, "name")?, text(root, "root")?);
            let set = set_text_of(answer)?;
            Ok(vec![tool::link(
                &B::default(),
                parts,
                &set,
                name,
                std::path::Path::new(root),
            )?])
        })
    }
}

/// Publishes a build: the record crate's publish writes the build into `folder` and answers its record.
///
/// # Safety
/// `inputs` holds `inputs_len` bytes, `folder` is NULL or NUL-terminated; `reply` as [`guarded`] takes it.
unsafe extern "C" fn publish(
    inputs: *const c_char,
    inputs_len: usize,
    folder: *const c_char,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("publish", reply, || {
            let (inputs, folder) = (
                bytes(inputs, inputs_len, "inputs")?,
                text(folder, "folder")?,
            );
            Ok(vec![aerie_record::store::publish(
                inputs,
                std::path::Path::new(folder),
            )?])
        })
    }
}

/// The store counters of this process under a root.
///
/// # Safety
/// `root` is NULL or NUL-terminated; `reply` as [`guarded`] takes it.
unsafe extern "C" fn state<B: Backend>(root: *const c_char, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("state", reply, || {
            let root = text(root, "root")?;
            Ok(vec![
                B::default().state("stats", std::path::Path::new(root))?
            ])
        })
    }
}

/// Merges the answers of the libraries of one build into one answer.
///
/// # Safety
/// `answers` holds `answers_len` bytes; `reply` as [`guarded`] takes it.
unsafe extern "C" fn merge(answers: *const c_char, answers_len: usize, reply: *mut ObReply) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("merge", reply, || {
            Ok(vec![lower::merge(bytes(answers, answers_len, "answers")?)?])
        })
    }
}

/// Raises the C++ kernels of a request into the IR.
///
/// # Safety
/// `request` holds `request_len` bytes; `reply` as [`guarded`] takes it.
unsafe extern "C" fn raise<B: Backend>(
    request: *const c_char,
    request_len: usize,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("raise", reply, || {
            Ok(vec![crate::raise::raise(
                &B::default(),
                bytes(request, request_len, "request")?,
            )?])
        })
    }
}

/// The correction planes of a kernel from their JSON text: an array of [correction plane, plane it corrects] pairs.
fn correction_pairs(text: &str) -> Result<Vec<(String, String)>, Refusal> {
    let pair = |item: &Json| match item.arr() {
        [correction, corrected] => correction
            .str()
            .zip(corrected.str())
            .map(|(a, b)| (a.to_string(), b.to_string())),
        _ => None,
    };
    Contract::parse(text)?
        .0
        .arr()
        .iter()
        .map(|item| {
            pair(item).ok_or_else(|| {
                bad("companions: a pair of two texts, [correction plane, plane it corrects]")
            })
        })
        .collect()
}

/// The author-form C++ text of the kernel whose statements are `roots`, nodes of the context.
///
/// # Safety
/// `ctx` is a live context the loader made, `roots` points at `n_roots` nodes of it, `name` is NULL or NUL-terminated and
/// `companions` holds `companions_len` bytes; `reply` as [`guarded`] takes it.
unsafe extern "C" fn author(
    ctx: *mut RxCtx,
    roots: *const u32,
    n_roots: usize,
    name: *const c_char,
    companions: *const c_char,
    companions_len: usize,
    reply: *mut ObReply,
) -> i32 {
    // SAFETY: as the caller states.
    unsafe {
        guarded("author", reply, || {
            if roots.is_null() && n_roots > 0 {
                return Err(badarg("roots is missing".into()));
            }
            let nodes = if n_roots == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(roots, n_roots)
            };
            let name = text(name, "name")?;
            let companions = bytes(companions, companions_len, "companions")?;
            let companions = if companions.is_empty() {
                vec![]
            } else {
                correction_pairs(companions)?
            };
            Ok(vec![aether_writers::author::kernel_text(
                ctx_of(ctx).cast(),
                nodes,
                name,
                &companions,
            )?])
        })
    }
}

/// The table of the backend `B`: what its library's one symbol hands out. Called once per library (the library keeps the
/// table): the identity's text is made here and lives for the process.
#[must_use]
pub fn table<B: Backend>() -> ObTable {
    let backend = B::default();
    let identity = CString::new(backend.identity()).unwrap_or_default();
    ObTable {
        abi: backend.abi(),
        reserved: 0,
        name: backend.name().as_ptr(),
        identity: Box::leak(identity.into_boxed_c_str()).as_ptr(),
        release,
        ctx_new,
        ctx_free,
        last_error,
        last_code,
        load,
        canonical,
        declare,
        render: render::<B>,
        facts: facts::<B>,
        lower: lower::<B>,
        card: card::<B>,
        machine: machine::<B>,
        build: build::<B>,
        link: link::<B>,
        state: state::<B>,
        merge,
        raise: raise::<B>,
        author,
        publish,
    }
}

#[cfg(test)]
mod tests {
    //! The status each kind of refusal maps to.
    use super::*;

    #[test]
    fn each_tool_side_kind_is_a_refusal_with_its_own_code() {
        use toolkit::Kind;
        for kind in [
            Kind::BadRequest,
            Kind::ToolAbsent,
            Kind::OverBudget,
            Kind::TimedOut,
            Kind::OutOfMemory,
            Kind::ToolFailed,
            Kind::Io,
        ] {
            let failure = Failure::from(toolkit::Refusal::new(kind, "why"));
            assert_eq!(failure.status, RX_REFUSED, "{kind:?}");
            assert_eq!(failure.code.to_str().unwrap(), kind.name(), "{kind:?}");
            assert_eq!(failure.message, "why", "{kind:?}");
        }
    }

    #[test]
    fn each_record_kind_is_a_refusal_with_its_own_code() {
        use aerie_record::refusal::Kind;
        for kind in [Kind::BadRequest, Kind::Io] {
            let refusal = aerie_record::refusal::Refusal {
                kind,
                message: "why".into(),
            };
            let failure = Failure::from(refusal);
            assert_eq!(failure.status, RX_REFUSED, "{kind:?}");
            assert_eq!(failure.code.to_str().unwrap(), kind.code(), "{kind:?}");
            assert_eq!(failure.message, "why", "{kind:?}");
        }
    }

    #[test]
    fn each_kind_has_its_status() {
        assert_eq!(status_of(RefusalKind::NotWritten), RX_REFUSED);
        assert_eq!(status_of(RefusalKind::BadRequest), RX_BADARG);
        assert_eq!(status_of(RefusalKind::Fault), RX_PANIC);
    }

    /// The build inputs of a publish, naming files under `{work}`.
    const PUBLISH_INPUTS: &str = include_str!("../tests/data/publish_inputs.json");

    /// A fresh folder named for `tag` under the temporary folder, with the files `PUBLISH_INPUTS` names.
    fn work_folder(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("aerie_door_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("work")).unwrap();
        for name in ["linked.so", "k.c", "k.o", "k.img.src", "k.img"] {
            std::fs::write(dir.join("work").join(name), name.as_bytes()).unwrap();
        }
        dir
    }

    /// `(status, code, text)` of the table's publish for `inputs` of `len` bytes and `folder`, the reply released after.
    fn published_through_the_table(
        inputs: *const c_char,
        len: usize,
        folder: &CStr,
    ) -> (i32, String, String) {
        let mut reply = ObReply {
            struct_size: u32::try_from(std::mem::size_of::<ObReply>()).unwrap(),
            n_parts: 0,
            code: std::ptr::null(),
            text: std::ptr::null(),
            len: 0,
            part_lens: [0; 4],
            keep: std::ptr::null_mut(),
        };
        let table = table::<crate::testing::TestHost>();
        // SAFETY: the texts are NUL-terminated or NULL as each test states; the reply is a live struct of the header's size.
        let status = unsafe { (table.publish)(inputs, len, folder.as_ptr(), &raw mut reply) };
        // SAFETY: the member wrote a NUL-terminated text and a static code, which stay valid until the release.
        let (code, text) = unsafe {
            (
                CStr::from_ptr(reply.code).to_str().unwrap().to_string(),
                CStr::from_ptr(reply.text).to_str().unwrap().to_string(),
            )
        };
        // SAFETY: the reply was written by this table and is released once.
        unsafe { (table.release)(&raw mut reply) };
        (status, code, text)
    }

    #[test]
    fn publish_answers_the_record_the_store_holds() {
        let dir = work_folder("answers");
        let work = dir.join("work").display().to_string();
        let inputs = CString::new(PUBLISH_INPUTS.replace("{work}", &work)).unwrap();
        let folder = dir.join("builds").join("c3".repeat(32));
        let at = CString::new(folder.display().to_string()).unwrap();
        let (status, code, text) =
            published_through_the_table(inputs.as_ptr(), inputs.as_bytes().len(), &at);
        assert_eq!((status, code.as_str()), (RX_OK, ""));
        assert_eq!(
            text,
            std::fs::read_to_string(folder.join("published.json")).unwrap()
        );
        assert!(text.starts_with(&format!(r#"{{"key":"{}""#, "c3".repeat(32))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn publish_refuses_a_text_it_will_not_take_with_the_record_code() {
        let folder = c"/nonexistent/builds/k";
        let (status, code, text) = published_through_the_table(c"{}".as_ptr(), 2, folder);
        assert_eq!((status, code.as_str()), (RX_REFUSED, "bad_request"));
        assert_eq!(
            text,
            "the publish inputs' name is absent or of another kind"
        );
    }

    #[test]
    fn publish_reads_the_length_it_is_given_and_refuses_a_cut_text() {
        let dir = work_folder("cut");
        let work = dir.join("work").display().to_string();
        let inputs = CString::new(PUBLISH_INPUTS.replace("{work}", &work)).unwrap();
        let folder = dir.join("builds").join("c3".repeat(32));
        let at = CString::new(folder.display().to_string()).unwrap();
        let cut = inputs.as_bytes().len() - 1;
        let (status, code, _) = published_through_the_table(inputs.as_ptr(), cut, &at);
        assert_eq!((status, code.as_str()), (RX_REFUSED, "bad_request"));
        assert!(!folder.exists(), "a cut text published a build");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn publish_that_cannot_write_its_folder_is_refused_with_the_io_code() {
        let dir = work_folder("io");
        let work = dir.join("work").display().to_string();
        let inputs = CString::new(PUBLISH_INPUTS.replace("{work}", &work)).unwrap();
        // the folder's parent is a file, so the folder cannot be made
        let at = CString::new(
            dir.join("work")
                .join("k.c")
                .join("build")
                .display()
                .to_string(),
        )
        .unwrap();
        let (status, code, _) =
            published_through_the_table(inputs.as_ptr(), inputs.as_bytes().len(), &at);
        assert_eq!((status, code.as_str()), (RX_REFUSED, "io"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn publish_without_its_inputs_or_with_bytes_that_are_not_text_is_a_bad_argument() {
        let folder = c"/nonexistent/builds/k";
        let (status, code, text) = published_through_the_table(std::ptr::null(), 4, folder);
        assert_eq!(
            (status, code.as_str(), text.as_str()),
            (RX_BADARG, "", "inputs is missing")
        );
        let bytes = [0xff_u8, 0xfe, 0];
        let (status, _, text) = published_through_the_table(bytes.as_ptr().cast(), 2, folder);
        assert_eq!((status, text.as_str()), (RX_BADARG, "inputs is not UTF-8"));
    }
}
