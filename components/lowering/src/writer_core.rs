//! The calls of the writer core that every backend shares, made through the writer door (`aether_writer.h`): the exports block of a
//! library set, the author text of a kernel and the planes of a group. Each answer is a text the writers own, copied out here and released; a
//! refusal arrives as its kind and the record `{"kind","reason"}`.
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, fault, Refusal, RefusalKind};
use aether_writers::door::{
    aw_author_text, aw_exports_block, aw_group_planes, aw_text, aw_text_free,
};
use raptor_door::safe::RxCtxPtr;
use std::ffi::{c_char, c_int, CString};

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
    let text = if out.bytes.is_null() {
        Ok(String::new())
    } else {
        // SAFETY: the writers filled `out` with `len` bytes they own.
        let bytes = unsafe { std::slice::from_raw_parts(out.bytes.cast::<u8>(), out.len) };
        String::from_utf8(bytes.to_vec())
            .map_err(|_| fault("the writers answered a text that is not UTF-8"))
    };
    // SAFETY: `out` is a text the writers filled, released once.
    unsafe { aw_text_free(&raw mut out) };
    let text = text?;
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
    //! Oracle: the writers' `exports` over the same sizes and the header's refusal kinds.
    use super::{author_text, exports_block, group_planes};
    use aether_contract::refuse::RefusalKind;
    use aether_contract::types::Exports;
    use aether_writers::unit::{exports, LIBRARY_SIZES};
    use raptor_door::safe::RxCtxPtr;

    #[test]
    fn the_exports_block_through_the_door_is_the_core_block_for_the_build_and_for_stated_sizes() {
        let derived = exports(&Exports::Derived, LIBRARY_SIZES).unwrap_or_default();
        assert_eq!(exports_block(None), Ok(derived));
        let five = [8, 16, 24, 32, 40];
        let stated = exports(&Exports::Sizes(five), LIBRARY_SIZES).unwrap_or_default();
        assert_eq!(exports_block(Some(five)), Ok(stated));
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
