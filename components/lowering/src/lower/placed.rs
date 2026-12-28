//! The placement of wide values: a kernel for a device, or whose loops the host runs interchanged, keeps each wide value that
//! needs a plane in a scratch plane, so the sample rows hold what a loop carries. The IR rewrite is the wing's; this module decides
//! when it runs, with which numbers of the deciding card, and how a two-path kernel's single step shares the planes of the fused
//! body.
use super::card::BuildNumbers;
use super::group::Grouping;
use super::real_bytes;
use super::request::{KernelRequest, Member, WideForm};
use super::stage_block::{KeyedRecord, PlaneRecord};
use super::{canonical, leaf_slots, Pending};
use crate::backend::InterchangedLoops;
use aether_contract::refuse::{bad, fault, Refusal};
use raptor_ir::door::RX_OK;
use raptor_ir::record::Ctx;
use raptor_wings::held::{
    held_plan, HeldDtype, HeldFrame, HeldLayout, HeldPlane, HeldStage, HeldStores, HeldUnit,
};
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

/// The bytes of the body's frame the held plan may fill for a stage over `unit`, from the record alone, as the writer states them for
/// the same unit. A frame array stands for a slice where one iteration of the text holds every write and read of it: the sample's,
/// in a body with no group (a group of lanes runs one loop over its lanes per phase, so a value made in one phase is read in
/// another), and the key's, in the key's own iteration, which also holds the scratch the group declares there. A unit over the run,
/// a fused unit and every stage of a writer that runs one sample per thread have no frame.
pub(super) fn frame_bytes(
    request: &KernelRequest,
    card: &BuildNumbers,
    (unit, grouping, fused): (HeldUnit, Grouping, bool),
) -> Result<i64, Refusal> {
    if fused || unit == HeldUnit::Once || held_layout(request)? == HeldLayout::ElementMajor {
        return Ok(0);
    }
    Ok(match grouping {
        Grouping::None if request.group != aether_contract::types::DEFAULT_GROUP => 0,
        Grouping::None => card.held_frame_bytes,
        Grouping::Phased => 0,
        Grouping::Key => {
            (card.held_frame_bytes - card.group_local_scratch_bytes.unwrap_or(0)).max(0)
        }
    })
}

/// How the writer spells the whole stores of a stage over `unit`, from the request alone: the plain per-sample form (`target[i]`)
/// for a stage of a plain body (no fused lanes), over the samples or the keys (not a stage over the run), with no group (a group
/// writes pointer outputs) and sinks summed with no compensation (a compensated policy writes through its own plane). A team stage
/// and a warp stage hold nothing and never reach the plan.
fn stores_of(
    request: &KernelRequest,
    (unit, grouping, fused): (HeldUnit, Grouping, bool),
) -> HeldStores {
    let plain = !fused
        && unit != HeldUnit::Once
        && grouping == Grouping::None
        && matches!(request.kind.sink, aether_contract::types::SinkPolicy::Plain);
    if plain {
        HeldStores::Plain
    } else {
        HeldStores::Sliced
    }
}

/// The stage over `unit` the held plan is made for, with the frame its record gives: `fused` tells whether the unit is a fused
/// group, and the grouping is the sinks'.
pub(super) fn held_stage(
    ctx: *mut Ctx,
    request: &KernelRequest,
    card: &BuildNumbers,
    (unit, sinks, fused): (HeldUnit, &[u32], bool),
) -> Result<HeldStage, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let grouping = super::group::grouping_of(unsafe { &*ctx }, sinks)?;
    Ok(HeldStage {
        unit,
        layout: held_layout(request)?,
        frame_bytes: frame_bytes(request, card, (unit, grouping, fused))?,
        stores: stores_of(request, (unit, grouping, fused)),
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
) -> Result<(Vec<u32>, Vec<PlaneRecord>, HeldFrame), Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; nothing else reads it while the plan rewrites the sinks.
    let (held, planes, frame) =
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
    Ok((held, planes.into_iter().map(record).collect(), frame))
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

/// The unit's body held, and a two-path unit's single step held beside it in planes of its own; the planes made. A unit that holds
/// values is never a thread box: it is planned with the layout of its writer, whatever the sinks would box as.
pub(super) fn hold_unit(
    ctx: *mut Ctx,
    request: &KernelRequest,
    card: &BuildNumbers,
    (unit, fused): (&mut Pending, bool),
) -> Result<Vec<PlaneRecord>, Refusal> {
    let mut taken = vec![];
    for body in std::iter::once(&unit.member).chain(unit.one_step.as_ref()) {
        // SAFETY: `ctx` is the live context the caller holds; it is only read here.
        taken.extend(names_under(unsafe { &*ctx }, &body.sinks).map_err(super::stages::wing)?);
    }
    let mut made = vec![];
    let stage = held_stage(
        ctx,
        request,
        card,
        (HeldUnit::Sample, &unit.member.sinks, fused),
    )?;
    let (sinks, planes, frame) = hold_sinks(ctx, stage, &unit.member.sinks, (&taken, None))?;
    taken.extend(planes.iter().map(|p| p.name.clone()));
    unit.member.sinks = sinks;
    unit.local = frame;
    made.extend(planes);
    if let Some(step) = unit.one_step.as_mut() {
        let (sinks, planes, frame) = hold_sinks(ctx, stage, &step.sinks, (&taken, None))?;
        step.sinks = sinks;
        unit.local.values += frame.values;
        unit.local.bytes += frame.bytes;
        unit.local.guarded += frame.guarded;
        made.extend(planes);
    }
    if !made.is_empty() {
        share_planes(ctx, unit, request.kernel_index_width()?)?;
    }
    Ok(made)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::card::TargetCards;
    use crate::testing::{device_writer_facts, host_writer_facts, FixtureCards};

    /// A request for a target served by a library of the writer kind `kind` ("host" or "device"), whose lanes cover `group` samples.
    fn request(kind: &str, group: i64) -> KernelRequest {
        let mut request = KernelRequest::from_json(
            r#"{"name": "k", "precision": "Float64", "target": "library", "kind": {"guard": "Default", "active_set": false, "sink": "Plain"}, "body": {"Plain": {"name": "k", "sinks": [0], "declared": [], "exempt": []}}}"#,
        )
        .unwrap();
        request.group = group;
        request.facts = if kind == "host" {
            host_writer_facts()
        } else {
            device_writer_facts()
        };
        request
    }

    /// The host card with a frame of `frame` bytes and group scratch of `scratch`.
    fn card(frame: i64, scratch: i64) -> BuildNumbers {
        let mut card = FixtureCards::host().deciding().clone();
        card.held_frame_bytes = frame;
        card.group_local_scratch_bytes = Some(scratch);
        card
    }

    /// The stage's stores are the slice of a plane when it is a plain unit that runs per sample with no group, no fused lanes and no
    /// compensated sink: the same table the writer states its stores by.
    #[test]
    fn the_stores_of_a_stage_are_plain_only_in_a_plain_per_sample_unit_with_no_group_and_no_compensated_sink(
    ) {
        let host = request("host", 1);
        let stores = |unit, grouping, fused| stores_of(&host, (unit, grouping, fused));
        assert_eq!(
            stores(HeldUnit::Sample, Grouping::None, false),
            HeldStores::Plain
        );
        assert_eq!(
            stores(HeldUnit::Once, Grouping::None, false),
            HeldStores::Sliced
        );
        assert_eq!(
            stores(HeldUnit::Sample, Grouping::None, true),
            HeldStores::Sliced
        );
        assert_eq!(
            stores(HeldUnit::Sample, Grouping::Phased, false),
            HeldStores::Sliced
        );
        assert_eq!(
            stores(HeldUnit::Sample, Grouping::Key, false),
            HeldStores::Sliced
        );
        let mut compensated = request("host", 1);
        compensated.kind.sink = aether_contract::types::SinkPolicy::Compensated {
            plane: "c".into(),
            output_slot: None,
            output_names: vec![],
        };
        assert_eq!(
            stores_of(&compensated, (HeldUnit::Sample, Grouping::None, false)),
            HeldStores::Sliced
        );
    }

    #[test]
    fn a_host_stage_over_the_samples_of_a_unit_with_no_group_takes_the_whole_frame() {
        let host = request("host", 1);
        let bytes =
            |unit, grouping| frame_bytes(&host, &card(131_072, 65_536), (unit, grouping, false));
        assert_eq!(bytes(HeldUnit::Sample, Grouping::None).unwrap(), 131_072);
        let fused = frame_bytes(
            &host,
            &card(131_072, 65_536),
            (HeldUnit::Sample, Grouping::None, true),
        );
        assert_eq!(fused.unwrap(), 0);
    }

    #[test]
    fn a_host_stage_that_shares_its_values_between_the_phases_of_a_group_takes_no_frame() {
        let card = card(131_072, 65_536);
        assert_eq!(
            frame_bytes(
                &request("host", 1),
                &card,
                (HeldUnit::Sample, Grouping::Phased, false)
            )
            .unwrap(),
            0
        );
        assert_eq!(
            frame_bytes(
                &request("host", 4),
                &card,
                (HeldUnit::Sample, Grouping::None, false)
            )
            .unwrap(),
            0
        );
    }

    #[test]
    fn a_host_stage_over_keys_takes_the_frame_less_the_scratch_its_group_declares() {
        let host = request("host", 1);
        let bytes = |scratch| {
            frame_bytes(
                &host,
                &card(131_072, scratch),
                (HeldUnit::Key, Grouping::Key, false),
            )
            .unwrap()
        };
        assert_eq!(bytes(65_536), 65_536);
        assert_eq!(bytes(0), 131_072);
        assert_eq!(bytes(200_000), 0);
    }

    #[test]
    fn the_run_a_device_writer_and_a_target_without_a_frame_take_none() {
        let card = card(131_072, 65_536);
        for grouping in [Grouping::None, Grouping::Phased, Grouping::Key] {
            assert_eq!(
                frame_bytes(
                    &request("host", 1),
                    &card,
                    (HeldUnit::Once, grouping, false)
                )
                .unwrap(),
                0
            );
            for unit in [HeldUnit::Sample, HeldUnit::Key, HeldUnit::Once] {
                assert_eq!(
                    frame_bytes(&request("device", 1), &card, (unit, grouping, false)).unwrap(),
                    0,
                    "{unit:?}"
                );
            }
        }
        let none = FixtureCards::host().deciding().clone();
        assert_eq!(none.held_frame_bytes, 0);
        for unit in [HeldUnit::Sample, HeldUnit::Key] {
            assert_eq!(
                frame_bytes(&request("host", 1), &none, (unit, Grouping::None, false)).unwrap(),
                0
            );
        }
    }
}
