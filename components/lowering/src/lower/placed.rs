//! The placement of wide values: a kernel for a device, or whose loops the host runs interchanged, keeps each wide value that
//! needs a plane in a scratch plane, so the sample rows hold what a loop carries. The IR rewrite is the wing's; this module decides
//! when it runs, with which numbers of the deciding card, and how a two-path kernel's single step shares the planes of the fused
//! body.
use super::card::BuildNumbers;
use super::real_bytes;
use super::request::{KernelRequest, Member, WideForm};
use super::stage_block::{KeyedRecord, PlaneRecord};
use super::{canonical, leaf_slots, Pending};
use crate::backend::InterchangedLoops;
use aether_contract::refuse::{bad, fault, Refusal};
use raptor_ir::door::RX_OK;
use raptor_ir::record::Ctx;
use raptor_wings::held::{held_plan, HeldDtype, HeldLayout, HeldPlane, HeldStage, HeldUnit};
use raptor_wings::lstsq::rw_lstsq_lowered;
use raptor_wings::place::rw_wide_place;
use raptor_wings::stages::names_under;
use rcore::integers::IndexWidth;
use std::ffi::{c_int, CString};

/// Whether the target runs the member's loops interchanged, as its backend answers, which is when its wide values are placed in
/// scratch planes.
pub(super) fn interchanged(
    ctx: *mut Ctx,
    member: &Member,
    (width, interchanged_loops): (IndexWidth, InterchangedLoops),
) -> Result<bool, Refusal> {
    let (walk, _) = canonical(ctx, member, width)?;
    Ok(!interchanged_loops(ctx, walk)?.is_empty())
}

/// The unit's body placed, and a two-path unit's single step placed beside it in planes of its own; whether anything changed.
pub(super) fn place_unit(
    ctx: *mut Ctx,
    request: &KernelRequest,
    card: &BuildNumbers,
    unit: &mut Pending,
) -> Result<bool, Refusal> {
    let (walk, _) = canonical(ctx, &unit.member, request.kernel_index_width()?)?;
    let held: Vec<String> = leaf_slots(ctx, walk)?.into_iter().map(|s| s.name).collect();
    let mut changed = false;
    if let Some(sinks) = place_sinks(ctx, request, card, &unit.member.sinks, &[])? {
        unit.member.sinks = sinks;
        changed = true;
    }
    if unit.one_step.is_some() {
        let (walk, _) = canonical(ctx, &unit.member, request.kernel_index_width()?)?;
        let made: Vec<String> = leaf_slots(ctx, walk)?
            .into_iter()
            .map(|slot| slot.name)
            .filter(|name| !held.contains(name))
            .collect();
        let step = unit
            .one_step
            .as_mut()
            .ok_or_else(|| fault("no single step"))?;
        if let Some(sinks) = place_sinks(ctx, request, card, &step.sinks, &made)? {
            step.sinks = sinks;
            changed = true;
        }
    }
    if changed {
        share_planes(ctx, unit, request.kernel_index_width()?)?;
    }
    Ok(changed)
}

/// How the writer lays out the held planes of a stage: element-major when it runs one sample per thread, which is the writer's own
/// fact, contiguous otherwise.
pub(super) fn held_layout(request: &KernelRequest) -> Result<HeldLayout, Refusal> {
    Ok(if request.build_writers()?.own_sample_per_thread {
        HeldLayout::ElementMajor
    } else {
        HeldLayout::Contiguous
    })
}

/// The stage over `unit` the held plan is made for: a boxed unit holds contiguous planes (a slice per sample, each lane writing its
/// own), an unboxed one the layout of its writer.
pub(super) fn held_stage(
    request: &KernelRequest,
    unit: HeldUnit,
    boxed: Option<usize>,
) -> Result<HeldStage, Refusal> {
    let layout = if boxed.is_some() {
        HeldLayout::Contiguous
    } else {
        held_layout(request)?
    };
    Ok(HeldStage {
        unit,
        layout,
        boxed,
    })
}

/// The sinks with every value above the fold threshold that nothing writes straight held in a plane of its own, and the planes as
/// the answer records them: a sample's plane for the samples of a unit, a plane of the run for a stage that runs once, a plane of a
/// key for a stage over the keys of `keys`. `taken` are the names the planes must not reuse.
pub(super) fn hold_sinks(
    ctx: *mut Ctx,
    stage: HeldStage,
    sinks: &[u32],
    (taken, keys): (&[String], Option<&KeyedRecord>),
) -> Result<(Vec<u32>, Vec<PlaneRecord>), Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; nothing else reads it while the plan rewrites the sinks.
    let (held, planes) =
        held_plan(unsafe { &mut *ctx }, sinks, stage, taken).map_err(super::stages::wing)?;
    let record = |plane: HeldPlane| PlaneRecord {
        name: plane.name,
        dtype: held_word(plane.dtype).to_string(),
        size: plane.size,
        layout: None,
        keys: keys.cloned().filter(|_| plane.unit == HeldUnit::Key),
        per_target: None,
        once: plane.unit == HeldUnit::Once,
        wide: false,
        fill: None,
    };
    Ok((held, planes.into_iter().map(record).collect()))
}

/// The word a plane record states a held plane's element type with.
fn held_word(dtype: HeldDtype) -> &'static str {
    match dtype {
        HeldDtype::Real => "real",
        HeldDtype::Bool => "bool",
        HeldDtype::Int32 => "int32",
        HeldDtype::Int64 => "int64",
        HeldDtype::Uint32 => "uint32",
        HeldDtype::Uint64 => "uint64",
    }
}

/// The unit's body held, planned for the thread box decided on its unheld sinks, and a two-path unit's single step held beside it in
/// planes of its own; the planes made. A box that cannot give every lane its slices (11.3 of the plane layout) is dropped and the unit
/// held as one sample at a time.
pub(super) fn hold_unit(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &super::Cards,
    unit: &mut Pending,
) -> Result<Vec<PlaneRecord>, Refusal> {
    let boxed = super::boxed::axis_of(unit.thread_box.as_ref());
    let mut taken = vec![];
    for body in std::iter::once(&unit.member).chain(unit.one_step.as_ref()) {
        // SAFETY: `ctx` is the live context the caller holds; it is only read here.
        taken.extend(names_under(unsafe { &*ctx }, &body.sinks).map_err(super::stages::wing)?);
    }
    let mut planned = plan_unit(ctx, request, (unit, &taken), boxed)?;
    if let Some(found) = unit.thread_box.as_ref().filter(|_| boxed.is_some()) {
        let boxed_text =
            unit.one_step.is_none() && super::boxed::text_can_be_box(request, &unit.member);
        let stands = super::boxed::stands_with_holds(cards, found, boxed_text);
        if !planned.made.is_empty() && !stands {
            unit.thread_box = None;
            planned = plan_unit(ctx, request, (unit, &taken), None)?;
        }
    }
    let Planned { sinks, step, made } = planned;
    unit.member.sinks = sinks;
    if let (Some(body), Some(sinks)) = (unit.one_step.as_mut(), step) {
        body.sinks = sinks;
    }
    if !made.is_empty() {
        share_planes(ctx, unit, request.kernel_index_width()?)?;
    }
    Ok(made)
}

/// What the held plan made of a unit: the sinks of its body and of its single step, and the planes.
struct Planned {
    /// The body's sinks, held.
    sinks: Vec<u32>,
    /// The single step's sinks, held, for a unit written as two paths.
    step: Option<Vec<u32>>,
    /// The planes made.
    made: Vec<PlaneRecord>,
}

/// The sinks of the unit's body and of its single step held for a box on `boxed`, and the planes made: nothing of the unit changes.
/// `taken` are the names the planes must not reuse.
fn plan_unit(
    ctx: *mut Ctx,
    request: &KernelRequest,
    (unit, taken): (&Pending, &[String]),
    boxed: Option<usize>,
) -> Result<Planned, Refusal> {
    let stage = held_stage(request, HeldUnit::Sample, boxed)?;
    let (sinks, mut made) = hold_sinks(ctx, stage, &unit.member.sinks, (taken, None))?;
    let mut taken = taken.to_vec();
    taken.extend(made.iter().map(|p| p.name.clone()));
    let mut held_step = None;
    if let Some(step) = &unit.one_step {
        // the single step runs for one sample at a time, as the unit's text for it is not a box
        let stage = held_stage(request, HeldUnit::Sample, None)?;
        let (sinks, planes) = hold_sinks(ctx, stage, &step.sinks, (&taken, None))?;
        held_step = Some(sinks);
        made.extend(planes);
    }
    Ok(Planned {
        sinks,
        step: held_step,
        made,
    })
}

/// Declares on the unit's body every argument its single step binds that the body does not, so both bodies read the planes of
/// both.
fn share_planes(ctx: *mut Ctx, unit: &mut Pending, width: IndexWidth) -> Result<(), Refusal> {
    let Some(step) = &unit.one_step else {
        return Ok(());
    };
    let (own, _) = canonical(ctx, &unit.member, width)?;
    let (other, _) = canonical(ctx, step, width)?;
    let held = leaf_slots(ctx, own)?;
    for slot in leaf_slots(ctx, other)? {
        if !held
            .iter()
            .any(|h| (h.role, &h.name) == (slot.role, &slot.name))
        {
            unit.member.declared.push(slot);
        }
    }
    Ok(())
}

/// The sinks with each wide value that needs a plane placed, or none when the pass leaves them as they are. `taken` are the plane
/// names it must not reuse.
pub(super) fn place_sinks(
    ctx: *mut Ctx,
    request: &KernelRequest,
    card: &BuildNumbers,
    sinks: &[u32],
    taken: &[String],
) -> Result<Option<Vec<u32>>, Refusal> {
    let limits = card
        .wide_limits(real_bytes(request.precision))
        .ok_or_else(|| fault("the build card has no wide thresholds for the scalar"))?;
    let text = |text: String| CString::new(text).map_err(|_| bad("a NUL in a plane name"));
    let form = text(format!("{:?}", request.settings.fold_form).to_lowercase())?;
    let taken = text(taken.join("\n"))?;
    let thread_form = (request.settings.wide_form == WideForm::Thread) as c_int;
    let (mut made, mut count, mut changed) = (vec![0u32; sinks.len()], 0usize, 0 as c_int);
    // SAFETY: `ctx` is the caller's live context; the buffers are sized as the header states.
    let status = unsafe {
        rw_wide_place(
            ctx,
            sinks.as_ptr(),
            sinks.len(),
            thread_form,
            limits.runtime_min.as_ptr(),
            limits.runtime_min.len(),
            limits.wide_min,
            &card.rolled_fold_min,
            form.as_ptr(),
            taken.as_ptr(),
            made.as_mut_ptr(),
            made.len(),
            &mut count,
            &mut changed,
        )
    };
    if status != RX_OK {
        return Err(super::door_refusal(ctx, "place", status));
    }
    made.truncate(count);
    Ok((changed != 0).then_some(made))
}

/// The sinks with every least-squares node lowered at the build's `max_dim`, the largest dimension one sample factors alone, or none
/// when there is no such node. The writer lowers the same nodes with the same limit before it renders, so the held plan is made
/// over the nodes it will read: the normal matrix a solve makes exists only once it is lowered.
pub(super) fn lower_least_squares(
    ctx: *mut Ctx,
    sinks: &[u32],
    max_dim: Option<i64>,
) -> Result<Option<Vec<u32>>, Refusal> {
    let limit = max_dim.unwrap_or(0);
    let (mut made, mut count, mut changed) = (vec![0u32; sinks.len()], 0usize, 0 as c_int);
    // SAFETY: `ctx` is the caller's live context; the buffers are sized as the header states, and a null limit is a target that states none.
    let status = unsafe {
        rw_lstsq_lowered(
            ctx,
            sinks.as_ptr(),
            sinks.len(),
            max_dim
                .as_ref()
                .map_or(std::ptr::null(), |_| &raw const limit),
            made.as_mut_ptr(),
            made.len(),
            &raw mut count,
            &raw mut changed,
        )
    };
    if status != RX_OK {
        return Err(super::door_refusal(ctx, "least squares", status));
    }
    made.truncate(count);
    Ok((changed != 0).then_some(made))
}

/// Lowers the least-squares nodes of the unit's body and of its single step in one pass, so a node both share is lowered once.
pub(super) fn lower_unit(
    ctx: *mut Ctx,
    max_dim: Option<i64>,
    unit: &mut Pending,
) -> Result<(), Refusal> {
    let step = unit
        .one_step
        .as_ref()
        .map_or(&[][..], |step| &step.sinks[..]);
    let all = [unit.member.sinks.as_slice(), step].concat();
    if let Some(lowered) = lower_least_squares(ctx, &all, max_dim)? {
        let (body, step) = lowered.split_at(unit.member.sinks.len());
        unit.member.sinks = body.to_vec();
        if let Some(one_step) = unit.one_step.as_mut() {
            one_step.sinks = step.to_vec();
        }
    }
    Ok(())
}
