//! The calls of the writer door (`aether_writer.h`): through a backend's own writer, its stated properties and the texts of its units;
//! through the core every backend shares, the exports block of a library set, the author text of a kernel and the planes of a
//! group. Each answer is a text the writers own, copied out here and released; a
//! refusal arrives as its kind and the record `{"kind","reason"}`.
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, fault, Refusal, RefusalKind};
use aether_writers::door::{
    aw_author_text, aw_exports_block, aw_group_planes, aw_render, aw_text, aw_text_free, aw_wing,
    aw_wing_facts, aw_written, aw_written_free,
};
use raptor_door::safe::RxCtxPtr;
use std::ffi::{c_char, c_int, CString};

/// The writer of a backend: the one the writer door hands its library, which states the writer's properties and writes its units.
#[derive(Debug, Clone, Copy)]
pub struct Writer {
    /// The writer, as the door's entry for it answers it: static, never freed.
    handle: *const aw_wing,
}

impl Writer {
    /// The writer `handle`, as the door's entry for it answered it.
    #[must_use]
    pub fn of(handle: *const aw_wing) -> Writer {
        Writer { handle }
    }

    /// The writer's stated properties, as the door answers them.
    ///
    /// # Errors
    /// The door's refusal of the writer, and a record that does not parse.
    pub fn facts(self) -> Result<Json, Refusal> {
        let mut out = empty();
        // SAFETY: `handle` is a static writer and `out` is valid for one write.
        let status = unsafe { aw_wing_facts(self.handle, &raw mut out) };
        Ok(Contract::parse(&answer(status, out)?)?.0)
    }

    /// The unit the JSON text `unit` describes, written by the writer over the walk `walk` of `ctx`: its text, body, entry and
    /// facts (one JSON object), in that order.
    ///
    /// # Errors
    /// The writers' refusal of the unit.
    pub fn render(self, ctx: RxCtxPtr, walk: u32, unit: &[u8]) -> Result<[String; 4], Refusal> {
        let mut out = aw_written {
            struct_size: u32::try_from(std::mem::size_of::<aw_written>()).unwrap_or(u32::MAX),
            text: empty(),
            body: empty(),
            entry: empty(),
            facts: empty(),
        };
        // SAFETY: `handle` is a static writer, `ctx` a live context, `unit` is valid for its length and `out` for one write.
        let status = unsafe {
            aw_render(
                self.handle,
                ctx.raw(),
                walk,
                unit.as_ptr().cast::<c_char>(),
                unit.len(),
                &raw mut out,
            )
        };
        let copies = [&out.text, &out.body, &out.entry, &out.facts].map(copied);
        // SAFETY: `out` holds the texts the writers filled, released once.
        unsafe { aw_written_free(&raw mut out) };
        let [text, body, entry, facts] = copies;
        let facts = settled(status, facts?)?;
        Ok([text?, body?, entry?, facts])
    }
}

/// The C++ exports block of a library set over the five layout sizes `sizes`, or over the build's own when none are stated.
///
/// # Errors
/// The writers' refusal of the sizes.
pub fn exports_block(sizes: Option<[u64; 5]>) -> Result<String, Refusal> {
    let stated = sizes.map_or_else(String::new, |five| {
        Json::Arr(five.iter().map(|n| Json::Num(n.to_string())).collect()).to_text()
    });
    let mut out = empty();
    // SAFETY: `stated` is valid for its length and `out` for one write.
    let status = unsafe { aw_exports_block(stated.as_ptr().cast(), stated.len(), &raw mut out) };
    answer(status, out)
}

/// The author-form text of the kernel `name` whose statements are the nodes `roots` of `ctx`, with the correction planes the
/// JSON text `companions` states as `[correction plane, plane it corrects]` pairs (no text for none).
///
/// # Errors
/// The writers' refusal of the kernel or of the companions' text, and a name holding a NUL byte.
pub fn author_text(
    ctx: RxCtxPtr,
    roots: &[u32],
    name: &str,
    companions: &str,
) -> Result<String, Refusal> {
    let name = CString::new(name).map_err(|_| bad("name: a text holding a NUL byte"))?;
    let mut out = empty();
    // SAFETY: `ctx` is a live context, `roots` is valid for its length, `name` is NUL-terminated, `companions` is valid for its
    // length and `out` for one write.
    let status = unsafe {
        aw_author_text(
            ctx.raw(),
            roots.as_ptr(),
            roots.len(),
            name.as_ptr(),
            companions.as_ptr().cast::<c_char>(),
            companions.len(),
            &raw mut out,
        )
    };
    answer(status, out)
}

/// The work array of a group-wide reduce or scan, as the writers lay it out.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkArray {
    /// The reduce or scan whose operand the array holds.
    pub node: u32,
    /// The element type of the operand.
    pub dtype: String,
    /// The lanes of the group: the length of the array.
    pub lanes: i64,
}

/// A plane the host text of a group reaches through a pointer hoisted before the group loop.
#[derive(Debug, Clone, PartialEq)]
pub struct HoistedPlane {
    /// The plane's name.
    pub name: String,
    /// Whether the unit writes the plane.
    pub written: bool,
}

/// The writers' planes of a group: its work arrays, in the order of the IR's combines, and its hoisted planes.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupPlanes {
    /// One per group-wide reduce or scan the body reads; none for a group with no static size.
    pub work_arrays: Vec<WorkArray>,
    /// The planes the host text reaches through pointers.
    pub hoisted_planes: Vec<HoistedPlane>,
}

/// The planes of the group node `group` for a unit whose sinks are `sinks`, before the unit exists.
///
/// # Errors
/// The writers' refusal of the group, and an answer that does not have the shape the header states.
pub fn group_planes(ctx: RxCtxPtr, sinks: &[u32], group: u32) -> Result<GroupPlanes, Refusal> {
    let stated = Json::Arr(sinks.iter().map(|n| Json::Num(n.to_string())).collect()).to_text();
    let mut out = empty();
    // SAFETY: `ctx` is a live context, `stated` is valid for its length and `out` for one write.
    let status = unsafe {
        aw_group_planes(
            ctx.raw(),
            stated.as_ptr().cast(),
            stated.len(),
            group,
            &raw mut out,
        )
    };
    let record = Contract::parse(&answer(status, out)?)?.0;
    let shape = |what: &str| fault(format!("the writers' group planes: {what}"));
    let work_arrays = record
        .get("work_arrays")
        .ok_or_else(|| shape("no work_arrays"))?
        .arr()
        .iter()
        .map(|item| {
            work_array_of(item)
                .ok_or_else(|| shape("a work array that is not {node, dtype, lanes}"))
        })
        .collect::<Result<_, _>>()?;
    let hoisted_planes = record
        .get("hoisted_planes")
        .ok_or_else(|| shape("no hoisted_planes"))?
        .arr()
        .iter()
        .map(|item| {
            hoisted_plane_of(item).ok_or_else(|| shape("a hoisted plane with no name or written"))
        })
        .collect::<Result<_, _>>()?;
    Ok(GroupPlanes {
        work_arrays,
        hoisted_planes,
    })
}

/// A work array of the writers' answer; `None` when a member is missing or of another kind.
fn work_array_of(item: &Json) -> Option<WorkArray> {
    Some(WorkArray {
        node: u32::try_from(item.get("node")?.int()?).ok()?,
        dtype: item.get("dtype")?.str()?.to_string(),
        lanes: item.get("lanes")?.int()?,
    })
}

/// A hoisted plane of the writers' answer; `None` when a member is missing or of another kind.
fn hoisted_plane_of(item: &Json) -> Option<HoistedPlane> {
    let Json::Bool(written) = item.get("written")? else {
        return None;
    };
    Some(HoistedPlane {
        name: item.get("name")?.str()?.to_string(),
        written: *written,
    })
}

/// A text for the writers to fill.
fn empty() -> aw_text {
    aw_text {
        bytes: std::ptr::null_mut(),
        len: 0,
    }
}

/// The text `out` holds, released after it is copied: the answer for status 0, else the refusal its record states.
fn answer(status: c_int, mut out: aw_text) -> Result<String, Refusal> {
    let text = copied(&out);
    // SAFETY: `out` is a text the writers filled, released once.
    unsafe { aw_text_free(&raw mut out) };
    settled(status, text?)
}

/// A copy of a text the writers filled.
fn copied(text: &aw_text) -> Result<String, Refusal> {
    if text.bytes.is_null() {
        return Ok(String::new());
    }
    // SAFETY: the writers filled `text` with `len` bytes they own.
    let bytes = unsafe { std::slice::from_raw_parts(text.bytes.cast::<u8>(), text.len) };
    String::from_utf8(bytes.to_vec())
        .map_err(|_| fault("the writers answered a text that is not UTF-8"))
}

/// The answer `text` for status 0, else the refusal its record `{"kind","reason"}` states with the status's kind.
fn settled(status: c_int, text: String) -> Result<String, Refusal> {
    if status == 0 {
        return Ok(text);
    }
    let record = Contract::parse(&text)?.0;
    let reason = record
        .get("reason")
        .and_then(Json::str)
        .unwrap_or(&text)
        .to_string();
    let kind = match status {
        1 => RefusalKind::NotWritten,
        2 => RefusalKind::BadRequest,
        _ => RefusalKind::Fault,
    };
    Err(Refusal { kind, reason })
}

#[cfg(test)]
mod tests {
    //! The core calls through the door against the core's own functions.
    //!
    //! Oracle: the header's statement of the exports block (the five layout sizes it is written over) and its refusal kinds.
    use super::{author_text, exports_block, group_planes};
    use aether_contract::refuse::RefusalKind;
    use raptor_door::safe::RxCtxPtr;

    #[test]
    fn the_exports_block_through_the_door_states_the_build_sizes_or_the_stated_five() {
        let derived = exports_block(None).unwrap();
        let five = [8, 16, 24, 32, 40];
        let stated = exports_block(Some(five)).unwrap();
        assert!(!derived.is_empty() && derived != stated);
        for size in five {
            assert!(stated.contains(&size.to_string()), "{size}: {stated}");
        }
    }

    #[test]
    fn a_refusal_of_the_door_keeps_its_kind_and_reason() {
        // SAFETY: the door refuses a null context before it reads one.
        let none = unsafe { RxCtxPtr::new(std::ptr::null_mut()) };
        let refused = author_text(none, &[], "k", "").unwrap_err();
        assert_eq!(refused.kind, RefusalKind::BadRequest);
        assert!(refused.reason.contains("no context"), "{}", refused.reason);
        let named = author_text(none, &[], "k\0", "").unwrap_err();
        assert_eq!(named.kind, RefusalKind::BadRequest);
    }

    #[test]
    fn the_group_planes_of_no_context_and_of_a_node_that_is_no_group_are_refused_by_the_door() {
        // SAFETY: the door refuses a null context before it reads one.
        let none = unsafe { RxCtxPtr::new(std::ptr::null_mut()) };
        let refused = group_planes(none, &[], 0).unwrap_err();
        assert_eq!(refused.kind, RefusalKind::BadRequest);
        let ctx = raptor_ir::door::rx_ctx_new();
        let missing = group_planes(crate::lower::door_ctx(ctx), &[0], 7);
        // SAFETY: `ctx` is not used again.
        unsafe { raptor_ir::door::rx_ctx_free(ctx) };
        assert!(missing.is_err(), "{missing:?}");
    }
}
