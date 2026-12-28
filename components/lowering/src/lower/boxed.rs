//! The thread box of a kernel: whether its plain entry is written with each thread serving several lanes along a non-fastest
//! axis, and the box's shape. The IR facts (which axis, whether the kernel's control and commits are sample-local) come from the
//! wing analysis; the lanes per thread come from the build card. A box the text of the library's writer cannot hold (a compensated
//! sum, a terminated flag) is dropped by that writer before it renders, and its answer says so.
use super::request::KernelRequest;
use aether_contract::refuse::{fault, Refusal};
use aether_contract::types::{Role, SinkPolicy, ThreadBox};
use raptor_ir::record::Ctx;
use raptor_wings::boxing::choose_box;

/// The sample axis of the box, as the held plan takes it.
pub(super) fn axis_of(thread_box: Option<&ThreadBox>) -> Option<usize> {
    thread_box
        .and_then(|found| found.axis)
        .and_then(|axis| usize::try_from(axis).ok())
}

/// Whether the writer's text for a unit of `member` can be a thread box: not with a compensated sum, which keeps its correction per
/// sample, and not with a flag a walk reads as terminated, which skips samples a box would run together. The writer decides the
/// same two facts (its `without_unholdable_box`), and refuses a unit that holds values with a box it cannot hold, so the box is
/// decided before the held plan with them.
pub(super) fn text_can_be_box(request: &KernelRequest, member: &super::Member) -> bool {
    matches!(request.kind.sink, SinkPolicy::Plain)
        && !member
            .declared
            .iter()
            .any(|slot| slot.role == Role::Terminated)
}

/// Whether a box that holds values is kept: every lane of it has a slice of each held plane, so the box stands on the host at any
/// stride, and on a target that runs one sample per thread only when the lanes of a warp touch few enough runs of samples, that is
/// from the card's `held_box_stride_min`. A unit written as two paths holds its values for one sample at a time, and a unit whose
/// text cannot be a box (`text_can_be_box`) is held unboxed.
pub(super) fn stands_with_holds(
    cards: &super::Cards,
    thread_box: &ThreadBox,
    boxed_text: bool,
) -> bool {
    boxed_text
        && cards
            .deciding
            .held_box_stride_min
            .is_none_or(|least| thread_box.stride >= least)
}

/// Decides the thread box of `unit` on its sinks as they stand, before its values are held: the held rewrite changes neither
/// whether the sinks box nor along which axis, and the held plan is made for the box.
pub(super) fn decide(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &super::Cards,
    unit: &mut super::Pending,
) -> Result<(), Refusal> {
    if unit.boxable {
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
