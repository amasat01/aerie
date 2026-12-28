//! The thread box of a kernel: whether its plain entry is written with each thread serving several lanes along a non-fastest
//! axis, and the box's shape. The IR facts (which axis, whether the kernel's control and commits are sample-local) come from the
//! wing analysis; the lanes per thread come from the build card. A box the text of the library's writer cannot hold (a compensated
//! sum, a terminated flag) is dropped by that writer before it renders, and its answer says so.
use super::request::KernelRequest;
use aether_contract::refuse::{fault, Refusal};
use aether_contract::types::ThreadBox;
use raptor_ir::record::Ctx;
use raptor_wings::boxing::choose_box;

/// Decides the thread box of `unit` on its sinks as they stand. A unit that holds values is never boxed (a box of lanes that each
/// bind a slice of every held plane is slower than the unit unboxed), so the caller decides after the held plan, and only for a unit
/// whose plan held no plane and holds no value in the body's frame.
pub(super) fn decide(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &super::Cards,
    unit: &mut super::Pending,
) -> Result<(), Refusal> {
    if unit.boxable && unit.local.values == 0 {
        unit.thread_box = thread_box(ctx, request, &unit.member.sinks, cards.target.box_lanes())?;
    }
    Ok(())
}

/// The thread box for the kernel whose sinks are `sinks` in `ctx`, or none: a scalar type the card has no entry for is written
/// without a box.
pub(super) fn thread_box(
    ctx: *mut Ctx,
    request: &KernelRequest,
    sinks: &[u32],
    box_lanes: &[(String, i64)],
) -> Result<Option<ThreadBox>, Refusal> {
    let scalar = format!("{:?}", request.precision).to_lowercase();
    let Some(&(_, card_lanes)) = box_lanes.iter().find(|(name, _)| *name == scalar) else {
        return Ok(None);
    };
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { ctx.as_ref() }.ok_or_else(|| fault("a null context"))?;
    let chosen = choose_box(context, sinks, request.group, card_lanes).map_err(super::wing)?;
    Ok(chosen.map(|found| ThreadBox {
        axis: Some(found.axis as i64),
        t: found.lanes,
        stride: found.stride,
    }))
}

/// The thread box of a stage over the samples whose sinks are `sinks`, when `may` (the stage may be boxed and its plan held no
/// plane and no value in the body's frame).
pub(super) fn decide_stage(
    ctx: *mut Ctx,
    (request, cards): (&KernelRequest, &super::Cards),
    sinks: &[u32],
    may: bool,
) -> Result<Option<ThreadBox>, Refusal> {
    if !may {
        return Ok(None);
    }
    thread_box(ctx, request, sinks, cards.target.box_lanes())
}
