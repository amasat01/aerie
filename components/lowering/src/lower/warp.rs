//! The warp form of a kernel built for the device: one warp serves a sample, and every wide value is held sliced across the warp's
//! lanes. The slicing is the wing's; this step decides whether a kernel takes the form. How many lanes one block serves, and so
//! the launch, is the library's writer's to decide and answer with the text, and the stage block of the unit states what it
//! answered. The numbers this step reads come from the device card.
use super::card::WarpForm;
use super::request::{Body, KernelRequest, Member, WideForm};
use super::stage_block::{StageSpace, TeamRecord};
use super::stages::{stage_facts_of, Note};
use super::{canonical, leaf_slots, wing, Cards, Pending};
use aether_contract::answer::TeamAnswer;
use aether_contract::refuse::{bad, nib, Refusal};
use aether_contract::types::{Form, Unit};
use raptor_ir::record::Ctx;
use raptor_wings::lanes::slice::{slice_sinks, SliceSpec};
use raptor_wings::stages::{stages, Stages};
use rcore::integers::IndexWidth;

/// The writers' unit as a warp per sample: the form alone. The lanes a block serves and the team of its block are the writer's to
/// decide, and it answers them with the text.
pub(super) fn shape(unit: &mut Unit) {
    unit.form = Form::WarpStage;
}

/// The team the writer answered for a unit written as a warp per sample, as the stage block of the unit states it.
pub(super) fn state_team(note: &mut Note, team: TeamAnswer) {
    if let Some(stage) = note.stage.as_mut() {
        stage.team = Some(TeamRecord {
            threads: team.threads,
            lanes: team.lanes,
            warps: team.warps,
            keys: None,
            scatter: None,
        });
    }
}

/// Whether the request asks for the warp form, or leaves it to the automatic choice. Only this library's own writer decides: the form
/// is written into this library's text and stated in the record of its target, and the cut the targets share never holds it.
fn asked(request: &KernelRequest) -> Result<Option<bool>, Refusal> {
    let device = request.build_writers()?.own_warp_form;
    Ok(match (request.settings.wide_form, device) {
        (WideForm::Team, true) => Some(true),
        (WideForm::Auto, true) => Some(false),
        _ => None,
    })
}

/// The step: a kernel that is one plain launch of wide values the form has a rule for becomes a warp per sample.
pub(super) fn slice(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    pending: Vec<Pending>,
) -> Result<Vec<Pending>, Refusal> {
    let Some(explicit) = asked(request)? else {
        return Ok(pending);
    };
    let Some(form) = cards.target.warp_form(request.precision) else {
        return Ok(pending);
    };
    let plain = matches!(request.body, Body::Plain(_)) && request.group == 1;
    pending
        .into_iter()
        .map(|unit| match plain && unit.segment.is_none() {
            true => one_unit(ctx, request, (&cards.deciding, form, explicit), unit),
            false => Ok(unit),
        })
        .collect()
}

/// One unit as a warp per sample, or as it is when the form has no rule for it.
fn one_unit(
    ctx: *mut Ctx,
    request: &KernelRequest,
    (deciding, form, explicit): (&super::card::BuildNumbers, WarpForm, bool),
    mut unit: Pending,
) -> Result<Pending, Refusal> {
    let bodies = std::iter::once(&unit.member).chain(unit.one_step.as_ref());
    for body in bodies {
        let facts = stage_facts_of(request, deciding, &body.declared)?;
        // SAFETY: `ctx` is the live context the caller holds; nothing else reads it while the stages are planned.
        let found = stages(unsafe { &mut *ctx }, &body.sinks, &facts).map_err(wing)?;
        if found != Stages::Whole {
            return Ok(unit);
        }
    }
    let spec = SliceSpec {
        warp: form.warp_size,
        slice_min: form.slice_min,
        team_min: form.team_min,
        fold_min: deciding.rolled_fold_min,
        explicit,
    };
    let Some(main) = sliced(ctx, &unit.member, spec)? else {
        return Ok(unit);
    };
    let single = match &unit.one_step {
        Some(step) => match sliced(ctx, step, spec)? {
            Some(sinks) => Some(sinks),
            None => return Ok(unit),
        },
        None => None,
    };
    // the warp form fixes the block, so a bound the request states could not hold: refused here, where the form is decided
    if let Some((threads, blocks)) = request.settings.launch_bounds {
        return Err(bad(format!(
            "launch_bounds ({threads}, {blocks}): '{}' is written as a warp per sample, whose block the warp form fixes; drop \
             launch_bounds or state wide_form='thread'",
            unit.member.name
        )));
    }
    let kept = kept_slots(ctx, &unit, &main, request.kernel_index_width()?)?;
    unit.member.sinks = main;
    unit.member.declared.extend(kept);
    if let (Some(step), Some(sinks)) = (unit.one_step.as_mut(), single) {
        step.sinks = sinks;
    }
    unit.note = Some(note(ctx, &unit.member)?);
    unit.boxable = false;
    unit.warp = true;
    Ok(unit)
}

/// The sinks of a body in the warp form, when it has one.
fn sliced(ctx: *mut Ctx, body: &Member, spec: SliceSpec) -> Result<Option<Vec<u32>>, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; nothing else reads it while the sinks are made.
    slice_sinks(unsafe { &mut *ctx }, &body.sinks, spec).map_err(wing)
}

/// The slots the kernel as written binds that its warp form no longer reads (a value the slicing dropped): they stay bound.
fn kept_slots(
    ctx: *mut Ctx,
    unit: &Pending,
    sinks: &[u32],
    width: IndexWidth,
) -> Result<Vec<super::request::DeclaredSlot>, Refusal> {
    let mut written = vec![];
    for body in std::iter::once(&unit.member).chain(unit.one_step.as_ref()) {
        written.extend(leaf_slots(ctx, canonical(ctx, body, width)?.0)?);
    }
    let sliced = Member {
        sinks: sinks.to_vec(),
        ..unit.member.clone()
    };
    let held = leaf_slots(ctx, canonical(ctx, &sliced, width)?.0)?;
    let mut kept: Vec<super::request::DeclaredSlot> = vec![];
    for slot in written {
        let bound = |other: &super::request::DeclaredSlot| {
            other.role == slot.role && other.name == slot.name
        };
        if !held.iter().any(bound) && !kept.iter().any(bound) {
            kept.push(slot);
        }
    }
    Ok(kept)
}

/// The refusal of a warp form over a body that stores a reduction over samples: a construct this build does not write.
fn stores_cells() -> Refusal {
    nib("a warp form that stores a reduction over samples")
}

/// What the answer's stage block says of the unit: one stage over the samples. The team it runs on is the writer's answer, put in
/// when the unit is written (`state_team`).
fn note(ctx: *mut Ctx, member: &Member) -> Result<Note, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { &*ctx };
    let cells = raptor_wings::stages::stored_cells(context, &member.sinks).map_err(wing)?;
    if !cells.is_empty() {
        return Err(stores_cells());
    }
    Ok(Note {
        stage: Some(super::stage_block::StageRecord {
            kernel: member.name.clone(),
            cells_in: vec![],
            cells_out: vec![],
            space: StageSpace::Samples,
            team: None,
        }),
        cells: vec![],
        planes: vec![],
        held: vec![],
        keyed: vec![],
        source: None,
    })
}

#[cfg(test)]
mod tests {
    //! A warp form over cells is refused as a construct, not as a fault.
    use super::*;
    use aether_contract::refuse::RefusalKind;

    #[test]
    fn a_warp_form_that_stores_cells_is_not_written() {
        assert_eq!(stores_cells().kind, RefusalKind::NotWritten);
    }
}
