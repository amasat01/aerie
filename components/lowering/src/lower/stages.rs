//! The split of a kernel into launches. A kernel that reads a value reduced over samples is cut at each such reduction into stages
//! run in sequence, and a kernel the host runs with interchanged loops has its wide values placed in scratch planes (shared by
//! name across the stages). The IR decisions are the wing's; this module turns each stage into a pending unit and notes what the
//! answer's stage block says of it.
use aether_contract::names::{self, CompanionPart};
use aether_contract::refuse::from_status;
use raptor_door::safe::{walk_accum_companions, Part, RxCtxPtr};
use rcore::integers::IndexWidth;
use std::collections::BTreeSet;

use super::active::{self, COUNT_PLANE, MAP_PLANE};
use super::card::BuildNumbers;
use super::meta_fill;
use super::placed::{
    held_stage, hold_sinks, hold_unit, interchanged, lower_least_squares, lower_unit, place_sinks,
    place_unit,
};
use super::request::{DeclaredSlot, KernelRequest, Member, PlaneFacts, ROLES};
use super::stage_block::{
    CellRecord, KeyedRecord, KeysGrid, PlaneRecord, ScatterGrid, StageBlock, StageRecord,
    StageSpace, TeamRecord,
};
use super::unit_meta::UnitMeta;
use super::unit_meta::{Body, Launch, SlotRole, WireDtype};
use super::{
    canonical, corrected_pairs, corrections_of, dtype_named, finished_slot, ranked_pairs,
    typed_walk, Cards, Pending, FINISHED_PLANE,
};
use aether_contract::refuse::{bad, fault, nib, Refusal};
use aether_contract::types::{
    Active, Dtype, Form, Grid, KeyAxis, Scalar, Step, StepOp, TeamShape, TeamStage, Walk,
};
use aether_contract::types::{Role, ThreadBox};
use raptor_ir::record::{Ctx, Fault};
use raptor_wings::held::HeldUnit;
use raptor_wings::scatter;
use raptor_wings::stages::Keyed;
use raptor_wings::stages::{
    names_under, scratch_planes, stages, stored_cells, Cell, Cut, Space, Stage, StageFacts, Stages,
};
use raptor_wings::team::{Grid as TeamGrid, Plane, TeamLimits, TeamSpec, Unit, WarpEntry};

/// What the answer's stage block holds of one unit.
#[derive(Clone)]
pub(crate) struct Note {
    /// The unit as a stage of its kernel; none for a whole unit that only holds values, which is no stage of anything.
    pub stage: Option<StageRecord>,
    /// The cells of the kernel (carried by its first unit).
    pub cells: Vec<CellRecord>,
    /// The scratch planes the unit's placement made.
    pub planes: Vec<PlaneRecord>,
    /// The held planes among them, each with the elements of a slice: the door's made slots of the unit read them.
    pub held: Vec<(String, i64)>,
    /// The keyed planes of the kernel (carried by its first unit).
    pub keyed: Vec<KeyedRecord>,
    /// The unit that lists the stages of a cut kernel (carried by its first unit).
    pub source: Option<UnitMeta>,
}

/// A wing refusal as the refusal of the request.
pub(super) fn wing(why: Fault) -> Refusal {
    match why {
        Fault::Refused(reason) => bad(reason),
        other => fault(format!("stages: {other:?}")),
    }
}

/// The step: each unit is cut at its reductions over samples and has its wide values placed where the target needs it.
pub(super) fn split(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    pending: Vec<Pending>,
) -> Result<Vec<Pending>, Refusal> {
    let mut out = vec![];
    for unit in pending {
        out.extend(one_unit(ctx, request, cards, unit)?);
    }
    Ok(out)
}

/// The warp rows this library's unit may take: those of the card for the build's scalar type when this library's writer writes the
/// warp form, none otherwise. The card has already dropped a double row for a device whose FP64 rate is low.
fn warp_rows(request: &KernelRequest, card: &BuildNumbers) -> Result<Vec<WarpEntry>, Refusal> {
    let scalar = match request.precision {
        Scalar::Float32 => "float32",
        Scalar::Float64 => "float64",
        Scalar::Emulated => return Ok(vec![]),
    };
    let writers = request.build_writers()?;
    if !writers.own_warp_form {
        return Ok(vec![]);
    }
    let fits = |row: &&WarpEntry| row.scalar == scalar;
    Ok(card.warp_entries.iter().filter(fits).cloned().collect())
}

/// What the split reads besides the IR: the request's settings and the deciding card's limits.
pub(super) fn stage_facts(
    request: &KernelRequest,
    card: &BuildNumbers,
) -> Result<StageFacts, Refusal> {
    // over an active set or a stated index set the launch runs some samples only: the inputs are compacted, and a row of a block
    // sum no listed sample writes is read all the same
    let over_set = request.kind.active_set || request.kind.samples.is_some();
    Ok(StageFacts {
        routed: request.settings.route_to_ordered
            || (request.precision == Scalar::Emulated
                && request.build_writers()?.emulated.sums_ordered),
        serial: card.serial_samples,
        team: TeamLimits {
            form: request.settings.linalg_form,
            max_dim: card.linalg_max_dim,
            team_max_dim: card.linalg_team_max_dim,
            copy_threads: card.copy_threads,
            team_threads: card.team_threads,
            team_threads_large: card.team_threads_large,
            forced: request.settings.team_threads,
            warp_threads: card.warp_size,
            warp_eigh: warp_rows(request, card)?,
        },
        in_place: !over_set,
        active_set: over_set,
        scatter: (card.scatter_max_chunks, card.scatter_threads),
        // the planes that rank others and those that hold a correction are a kernel's declaration: `stage_facts_of` states them
        winners: vec![],
        companions: vec![],
        index_width: request.kernel_index_width()?,
    })
}

/// [`stage_facts`] with the relations the kernel declares: each plane that ranks another and each correction plane with the plane
/// it corrects. Every split of a kernel's sinks into stages reads them from here, since an accumulate whose correction plane is
/// not among them is refused by name.
pub(super) fn stage_facts_of(
    request: &KernelRequest,
    card: &BuildNumbers,
    declared: &[DeclaredSlot],
) -> Result<StageFacts, Refusal> {
    Ok(StageFacts {
        winners: ranked_pairs(declared),
        companions: corrected_pairs(declared),
        ..stage_facts(request, card)?
    })
}

/// The units one pending unit lowers to.
fn one_unit(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    mut unit: Pending,
) -> Result<Vec<Pending>, Refusal> {
    let card = &cards.deciding;
    // A warp per sample is one launch with no stages and no placed value: the slicing already decided where its values live.
    if unit.warp {
        return Ok(vec![unit]);
    }
    let facts = stage_facts_of(request, card, &unit.member.declared)?;
    // SAFETY: `ctx` is the live context the caller holds; nothing else reads it while the stages are made.
    let found = stages(unsafe { &mut *ctx }, &unit.member.sinks, &facts).map_err(wing)?;
    match found {
        Stages::Refused(why) => Err(nib(format!("{}: {why}", unit.member.name))),
        Stages::Unwritten => Err(nib(
            "the block stages of a sum over the samples of a key of this shape",
        )),
        Stages::Whole => {
            lower_unit(ctx, cards.target.numbers().linalg_max_dim, &mut unit)?;
            let placed =
                placement_wanted(ctx, request, cards, (&unit.member, unit.lanes.is_some()))?
                    && place_unit(ctx, request, card, &mut unit)?;
            super::boxed::decide(ctx, request, cards, &mut unit)?;
            let held = if cards.scratch_planes {
                hold_unit(ctx, request, cards, &mut unit)?
            } else {
                vec![]
            };
            if placed || !held.is_empty() {
                unit.note = Some(whole_note(ctx, &unit, (placed, held))?);
            }
            Ok(vec![unit])
        }
        Stages::Cut(cut) => {
            if unit.one_step.is_some() || unit.segment.is_some() {
                return Err(bad(format!(
                    "{} reads a value reduced over samples inside a stepping or segmented kernel",
                    unit.member.name
                )));
            }
            if !cut.keyed.is_empty() && request.group != 1 {
                return Err(bad(format!(
                    "{} reduces over some sample axes and declares a group",
                    unit.member.name
                )));
            }
            staged(ctx, request, cards, (unit, cut))
        }
    }
}

/// Whether wide values are placed in scratch planes for the body: when this library's writer writes one sample per thread (a fused group is never placed), else
/// when the host runs its loops interchanged, which a target that writes one sample at a time never does. The body is given with
/// whether it is a fused group.
fn placement_wanted(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    (member, fused): (&Member, bool),
) -> Result<bool, Refusal> {
    let device = request.build_writers()?.own_sample_per_thread && !fused;
    let asked = (request.kernel_index_width()?, cards.interchanged_loops);
    Ok(device || (cards.deciding.interchanges_loops && interchanged(ctx, member, asked)?))
}

/// What a placed or holding whole kernel says of itself: the planes its placement and its held plan made, and, when it is placed,
/// the one stage it is and its cells. A unit that only holds is not split: it keeps its own cells and records no stage.
fn whole_note(
    ctx: *mut Ctx,
    unit: &Pending,
    (placed, held): (bool, Vec<PlaneRecord>),
) -> Result<Note, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { &*ctx };
    let mut sinks = unit.member.sinks.clone();
    sinks.extend(unit.one_step.iter().flat_map(|step| step.sinks.clone()));
    let cells = if placed {
        cell_records(
            stored_cells(context, &unit.member.sinks).map_err(wing)?,
            &[],
        )
    } else {
        vec![]
    };
    Ok(Note {
        stage: placed.then(|| StageRecord {
            kernel: unit.member.name.clone(),
            cells_in: vec![],
            cells_out: vec![],
            space: StageSpace::Samples,
            team: None,
        }),
        cells,
        held: slices(&held),
        planes: [planes_under(context, &sinks)?, held].concat(),
        keyed: vec![],
        source: None,
    })
}

/// The planes of `held` as the names and slice sizes of the made slots that read them.
fn slices(held: &[PlaneRecord]) -> Vec<(String, i64)> {
    held.iter().map(|p| (p.name.clone(), p.size)).collect()
}

/// The cells as the answer records them: one a later stage reads is the runtime's own unless the caller declares it.
pub(super) fn cell_records(cells: Vec<Cell>, declared: &[String]) -> Vec<CellRecord> {
    cells
        .into_iter()
        .map(|c| CellRecord {
            internal: c.internal && !declared.contains(&c.name),
            name: c.name,
            columns: c.columns,
            op: c.op,
        })
        .collect()
}

/// The scratch planes of the placed values under the sinks.
fn planes_under(context: &Ctx, sinks: &[u32]) -> Result<Vec<PlaneRecord>, Refusal> {
    let planes = scratch_planes(context, sinks).map_err(wing)?;
    Ok(planes
        .into_iter()
        .map(|p| PlaneRecord {
            name: p.name,
            dtype: p.dtype,
            size: p.size,
            layout: None,
            keys: None,
            per_target: None,
            once: false,
            wide: true,
            fill: None,
        })
        .collect())
}

/// The slots a stage declares: its kernel's, and the finished-count plane when the kernel finishes samples. The compensation planes
/// of the kernel's sums, which a caller may declare for the whole kernel, are left out: the walk of the stage makes those of the
/// sums the stage stores, so a plane another stage's sum compensates is not bound here. A correction plane of the kernel is declared
/// only by a stage that stores the plane it corrects; `made` are the correction planes the cut made, which are added for the
/// cells this stage stores.
fn stage_declared(
    ctx: *mut Ctx,
    base: &Member,
    (stage_sinks, made): (&[u32], &[DeclaredSlot]),
    width: IndexWidth,
) -> Result<Vec<DeclaredSlot>, Refusal> {
    let (walk, _) = canonical(ctx, base, width)?;
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let summed = raptor_wings::cells::walk_companions(unsafe { &*ctx }, walk).map_err(wing)?;
    let declared: Vec<DeclaredSlot> = base
        .declared
        .iter()
        .filter(|slot| {
            slot.name != FINISHED_PLANE && !summed.iter().any(|(_, comp)| *comp == slot.name)
        })
        .cloned()
        .collect();
    let mut member = Member {
        declared: with_corrections(ctx, declared, (stage_sinks, made)),
        ..base.clone()
    };
    member.declared.extend(finished_slot(ctx, &member, width));
    Ok(member.declared)
}

/// `declared` as one stage states it: a correction plane the kernel declared belongs to a stage that stores the plane it corrects
/// (elsewhere nothing writes it, and a slot no stage writes is one the caller would have to bind), and the correction planes the cut
/// made for the cells the stage stores are added.
fn with_corrections(
    ctx: *mut Ctx,
    declared: Vec<DeclaredSlot>,
    (stage_sinks, made): (&[u32], &[DeclaredSlot]),
) -> Vec<DeclaredSlot> {
    let held = corrections_of(ctx, &declared, stage_sinks);
    let mut out: Vec<DeclaredSlot> = declared
        .into_iter()
        .filter(|slot| slot.companion_of.is_none() || held.contains(slot))
        .collect();
    out.extend(corrections_of(ctx, made, stage_sinks));
    out
}

/// The correction planes the cut made, each as the slot that states the cell it corrects: the cut made the plane, so it is the
/// cut that declares it, typed as the commit it wrote into the plane.
fn cut_corrections(ctx: *mut Ctx, cut: &Cut) -> Result<Vec<DeclaredSlot>, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { &*ctx };
    let commits: Vec<u32> = cut
        .stages
        .iter()
        .flat_map(|stage| stage.sinks.iter().copied())
        .collect();
    let missing = || {
        fault("a correction plane the cut made, written by no stage, or of a type the request does not know")
    };
    cut.companions
        .iter()
        .map(|(plane, corrected)| {
            let commit = *commits
                .iter()
                .find(|&&sink| {
                    context
                        .str_field(sink, "name")
                        .is_ok_and(|name| name == *plane)
                })
                .ok_or_else(missing)?;
            let node = &context.nodes[commit as usize];
            Ok(DeclaredSlot {
                role: Role::PlaneOut,
                name: plane.clone(),
                dtype: dtype_named(&node.dtype).ok_or_else(missing)?,
                shape: node.shape.clone(),
                tag: node.tag.clone(),
                axes: super::axes_of(&raptor_ir::value::text_val(
                    &context.field(commit, "axes").map_err(wing)?,
                )),
                zeroed: false,
                counts: None,
                winner_of: None,
                companion_of: Some(corrected.clone()),
                like: None,
                facts: PlaneFacts::default(),
            })
        })
        .collect()
}

/// The compensation planes of the sums and keyed adds of `whole` that no stage of `stages` declares. A stage's walk declares those
/// of the adds it stores; an add the stages hold exactly has none.
fn unheld_compensations(
    ctx: *mut Ctx,
    whole: &Member,
    stages: &[Pending],
    width: IndexWidth,
) -> Result<BTreeSet<String>, Refusal> {
    let (walk, _) = canonical(ctx, whole, width)?;
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let summed = raptor_wings::cells::walk_companions(unsafe { &*ctx }, walk).map_err(wing)?;
    let keyed = companion_pairs(super::door_ctx(ctx), walk)?;
    let mut unheld: BTreeSet<String> = summed
        .into_iter()
        .map(|(_, plane)| plane)
        .chain(keyed.into_iter().map(|(plane, _)| plane))
        .collect();
    for stage in stages {
        let (walk, _) = canonical(ctx, &stage.member, width)?;
        for slot in typed_walk(ctx, walk)?.slots {
            unheld.remove(&slot.name);
        }
    }
    Ok(unheld)
}

/// Takes the planes of `names` out of the walk's slots, each with the slots that carry the extents of its run-time axes.
fn drop_planes(walk: &mut Walk, names: &BTreeSet<String>) {
    let extents: BTreeSet<String> = walk
        .slots
        .iter()
        .filter(|slot| names.contains(&slot.name))
        .flat_map(|slot| {
            let open = slot.axes.iter().flatten().filter(|a| a.extent.is_none());
            open.map(|a| aether_contract::names::extent_name(&slot.name, &a.label))
        })
        .collect();
    walk.slots
        .retain(|slot| !names.contains(&slot.name) && !extents.contains(&slot.name));
}

/// The unit of a cut kernel that lists its stages and has no entry of its own: its slots are what the caller binds over the whole
/// kernel, less the planes of `unlisted`, and its digest is that of the kernel's walk. Its launch is the caller's view too: the
/// kernel's sample space and the declared axes of its sink planes.
pub(super) fn source_unit(
    ctx: *mut Ctx,
    request: &KernelRequest,
    member: &Member,
    unlisted: &BTreeSet<String>,
) -> Result<UnitMeta, Refusal> {
    // An index set is the caller's: the source lists the planes of it that the stages read, so each stage's plane joins a source slot.
    let mut member = member.clone();
    if active::reads_set(request) {
        member
            .declared
            .retain(|slot| slot.name != MAP_PLANE && slot.name != COUNT_PLANE);
        member.declared.extend(active::index_planes(request));
    }
    let (walk, digest) = canonical(ctx, &member, request.kernel_index_width()?)?;
    let mut typed = typed_walk(ctx, walk)?;
    drop_planes(&mut typed, unlisted);
    let mut slots = meta_fill::slots(ctx, walk, &typed, request)?;
    // the planes the run makes are scratch planes of the stages: the caller never binds them
    let own = own_planes(&member);
    slots.retain(|slot| !own.iter().any(|made| made.name == slot.name));
    // the read of a plane the kernel writes and ranks winners of is the finished value its own launches read, not an input: the
    // source lists the plane once, as written, as the cut of a plane read after another launch writes it does
    let ranked: BTreeSet<&str> = member
        .declared
        .iter()
        .filter_map(|slot| slot.winner_of.as_deref())
        .collect();
    let written: BTreeSet<String> = slots
        .iter()
        .filter(|slot| slot.role == SlotRole::PlaneOut)
        .map(|slot| slot.name.clone())
        .collect();
    slots.retain(|slot| {
        slot.role != SlotRole::Lookup
            || !ranked.contains(slot.name.as_str())
            || !written.contains(&slot.name)
    });
    let mut launch = Launch {
        group: request.group,
        sample_labels: request
            .sample_space
            .iter()
            .map(|a| a.label.clone())
            .collect(),
        sample_extents: request
            .sample_space
            .iter()
            .map(|a| a.extent.unwrap_or(-1))
            .collect(),
        plane_axes: meta_fill::plane_axes(&typed, &slots),
        ..Launch::default()
    };
    if active::reads_set(request) {
        meta_fill::mark_set(&mut launch, request, &slots);
    }
    Ok(UnitMeta {
        flags: meta_fill::checked(request, &slots),
        name: format!("{}_source", member.name),
        digest,
        precision: meta_fill::scalar(request.precision),
        body: Body {
            access: meta_fill::access(typed.access),
            slots,
            ..Body::default()
        },
        launch,
        ..UnitMeta::default()
    })
}

/// The scratch planes of the kernel of `member` that its own launches write and read, and no caller binds: the slots that state the
/// plane whose extents they take.
fn own_planes(member: &Member) -> Vec<&DeclaredSlot> {
    member
        .declared
        .iter()
        .filter(|slot| slot.like.is_some())
        .collect()
}

/// The scratch plane the run makes for the own plane `slot`, of the slot's own element type: one value per element of the plane it
/// takes its extents from, a winner plane holding all ones (the largest unsigned sample number) before any sample claims an element.
fn own_scratch(slot: &DeclaredSlot) -> Result<PlaneRecord, Refusal> {
    let refused = || {
        nib(format!(
            "{}: a plane the run makes of type {}",
            slot.name,
            slot.dtype.name()
        ))
    };
    let dtype = match &slot.dtype {
        Dtype::F64 | Dtype::F32 => WireDtype::Real,
        other => WireDtype::of_integer(other.name())
            .map(|(wire, _)| wire)
            .ok_or_else(refused)?,
    };
    let fill = match &slot.winner_of {
        Some(ranked) => Some(dtype.all_ones().ok_or_else(|| {
            bad(format!(
                "{}: the winner array of {ranked} holds sample numbers, an unsigned integer, not {}",
                slot.name,
                dtype.word()
            ))
        })?),
        None => None,
    };
    Ok(PlaneRecord {
        name: slot.name.clone(),
        dtype: dtype.word().to_string(),
        size: 1,
        layout: None,
        keys: None,
        per_target: slot.like.clone(),
        once: false,
        wide: false,
        fill,
    })
}

/// Whether a stage of the cut that runs on no team asks for its wide values in scratch planes.
fn wide_wanted(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    (unit, cut, made): (&Pending, &Cut, &[DeclaredSlot]),
) -> Result<bool, Refusal> {
    let mut wide = false;
    for stage in cut.stages.iter().filter(|stage| stage.team.is_none()) {
        let declared = stage_declared(
            ctx,
            &unit.member,
            (&stage.sinks, made),
            request.kernel_index_width()?,
        )?;
        let member = Member {
            sinks: stage.sinks.clone(),
            declared,
            ..unit.member.clone()
        };
        wide |= placement_wanted(ctx, request, cards, (&member, unit.lanes.is_some()))?;
    }
    Ok(wide)
}

/// The names the sinks of the stages of a cut use.
fn stage_names(ctx: *mut Ctx, cut: &Cut) -> Result<Vec<String>, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { &*ctx };
    let mut taken = vec![];
    for stage in &cut.stages {
        taken.extend(names_under(context, &stage.sinks).map_err(wing)?);
    }
    Ok(taken)
}

/// The names and slice sizes of the planes a stage holds.
type Slices = Vec<(String, i64)>;

/// The held values of a stage placed in planes, which are added to `planes` with their names to `taken`: a plane of a key for a
/// stage over keys. A team stage holds nothing: its sinks are markers. The stage's thread box is decided on its sinks as they stand
/// when `of_unit` names the unit it may box (its slots decide whether the text can be a box), the values are planned for it, and it
/// is dropped when it cannot give every lane its slices; the box that stands is returned.
fn hold_stage(
    ctx: *mut Ctx,
    (request, cards): (&KernelRequest, &Cards),
    (sinks, planes, taken): (&mut Vec<u32>, &mut Vec<PlaneRecord>, &mut Vec<String>),
    (space, team, of_unit): (&StageSpace, &Option<TeamSpec>, Option<&Member>),
) -> Result<(Slices, Option<ThreadBox>), Refusal> {
    let mut thread_box = match of_unit {
        Some(_) => super::boxed::thread_box(ctx, request, sinks, cards.target.box_lanes())?,
        None => None,
    };
    if team.is_some() || !cards.scratch_planes {
        return Ok((vec![], thread_box));
    }
    let (unit, keys) = match space {
        StageSpace::Samples => (HeldUnit::Sample, None),
        StageSpace::Run => (HeldUnit::Once, None),
        StageSpace::Keys(keyed) => (HeldUnit::Key, Some(keyed)),
    };
    let boxed = super::boxed::axis_of(thread_box.as_ref());
    let stage = held_stage(request, unit, boxed)?;
    let (mut held, mut made) = hold_sinks(ctx, stage, sinks, (taken, keys))?;
    if let Some(found) = thread_box.as_ref().filter(|_| boxed.is_some()) {
        let boxed_text =
            of_unit.is_some_and(|member| super::boxed::text_can_be_box(request, member));
        if !made.is_empty() && !super::boxed::stands_with_holds(cards, found, boxed_text) {
            thread_box = None;
            let stage = held_stage(request, unit, None)?;
            (held, made) = hold_sinks(ctx, stage, sinks, (taken, keys))?;
        }
    }
    taken.extend(made.iter().map(|p| p.name.clone()));
    let sizes = slices(&made);
    planes.extend(made);
    *sinks = held;
    Ok((sizes, thread_box))
}

/// The sinks of a stage with its least-squares nodes lowered, as the writer lowers them; a team stage's sinks are markers.
fn lowered_stage(ctx: *mut Ctx, cards: &Cards, stage: &Stage) -> Result<Vec<u32>, Refusal> {
    if stage.team.is_some() {
        return Ok(stage.sinks.clone());
    }
    let max_dim = cards.target.numbers().linalg_max_dim;
    Ok(lower_least_squares(ctx, &stage.sinks, max_dim)?.unwrap_or_else(|| stage.sinks.clone()))
}

/// The pending units of a cut kernel, its wide values placed in scratch planes shared across the stages.
fn staged(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    (unit, cut): (Pending, Cut),
) -> Result<Vec<Pending>, Refusal> {
    let mut taken = stage_names(ctx, &cut)?;
    let cells = cell_records(cut.cells.clone(), &request.planes);
    let keyed: Vec<KeyedRecord> = cut.keyed.iter().map(keyed_record).collect();
    let made = cut_corrections(ctx, &cut)?;
    let wide = wide_wanted(ctx, request, cards, (&unit, &cut, &made))?;
    let mut out = vec![];
    for (index, stage) in cut.stages.iter().enumerate() {
        let name = match index {
            0 => unit.member.name.clone(),
            n => format!("{}_{}", unit.member.name, n + 1),
        };
        let mut sinks = lowered_stage(ctx, cards, stage)?;
        let mut planes = team_planes(stage.team.as_ref(), request.precision == Scalar::Emulated);
        if wide && stage.team.is_none() && stage.space == Space::Samples {
            if let Some(placed) = place_sinks(ctx, request, &cards.deciding, &sinks, &taken)? {
                // SAFETY: `ctx` is the live context the caller holds; it is only read here.
                planes = planes_under(unsafe { &*ctx }, &placed)?;
                taken.extend(planes.iter().map(|p| p.name.clone()));
                sinks = placed;
            }
        }
        let first = index == 0;
        let team = stage.team.clone();
        let space = space_record(stage, &cut.keyed, &unit.member.name)?;
        let apart = space.is_apart();
        let boxable = unit.boxable && team.is_none() && !apart;
        let (held, thread_box) = hold_stage(
            ctx,
            (request, cards),
            (&mut sinks, &mut planes, &mut taken),
            (&space, &team, boxable.then_some(&unit.member)),
        )?;
        let declared = match &team {
            Some(spec) if !spec.steps.is_empty() => {
                let mut held: Vec<DeclaredSlot> = unit
                    .member
                    .declared
                    .iter()
                    .filter(|_| first)
                    .cloned()
                    .collect();
                held.extend(read_slots(ctx, &spec.reads)?);
                with_corrections(ctx, held, (&stage.sinks, &made))
            }
            _ => stage_declared(
                ctx,
                &unit.member,
                (&stage.sinks, &made),
                request.kernel_index_width()?,
            )?,
        };
        out.push(Pending {
            member: Member {
                name: name.clone(),
                sinks,
                declared,
                ..unit.member.clone()
            },
            segment: None,
            one_step: None,
            // a stage over the run or over the keys has no samples to range over
            active: unit.active.clone().filter(|_| !apart),
            lanes: unit.lanes.clone().filter(|_| !apart),
            boxable,
            thread_box,
            team: team.clone(),
            note: Some(Note {
                stage: Some(StageRecord {
                    kernel: name,
                    cells_in: stage.cells_in.clone(),
                    cells_out: stage.cells_out.clone(),
                    space,
                    team: team.as_ref().map(team_record),
                }),
                cells: if first { cells.clone() } else { vec![] },
                planes,
                held,
                keyed: if first { keyed.clone() } else { vec![] },
                source: None,
            }),
            warp: false,
            group: None,
            auto_set: None,
            exports_block: true,
        });
    }
    if cut.stages.len() > 1 {
        let unheld = unheld_compensations(ctx, &unit.member, &out, request.kernel_index_width()?)?;
        let source = source_unit(ctx, request, &unit.member, &unheld)?;
        if let Some(note) = out.first_mut().and_then(|first| first.note.as_mut()) {
            note.source = Some(source);
            for slot in own_planes(&unit.member) {
                note.planes.push(own_scratch(slot)?);
            }
        }
    }
    Ok(out)
}

/// Whether the unit's note is a block of its own: a unit that covers one run of a segmented input is an alternative of its
/// dispatch group, and a unit that only holds is no stage of anything.
fn is_own_block(unit: &Pending, note: &Note) -> bool {
    unit.segment.is_some() || note.stage.is_none()
}

/// The held planes the unit `at` of `pending` reads its made slots from, as the names and slice sizes: its own when its note is
/// a block of its own, else those of the units that share the one sequence of stages. A name is only unique within a block, as
/// the alternatives of a group each name their planes from `hd0`.
pub(super) fn held_seen_by(pending: &[Pending], at: usize) -> Vec<(String, i64)> {
    let own = pending[at]
        .note
        .as_ref()
        .is_none_or(|note| is_own_block(&pending[at], note));
    pending
        .iter()
        .enumerate()
        .filter_map(|(i, unit)| Some((i, unit, unit.note.as_ref()?)))
        .filter(|&(i, unit, note)| {
            if own {
                i == at
            } else {
                !is_own_block(unit, note)
            }
        })
        .flat_map(|(_, _, note)| note.held.clone())
        .collect()
}

/// The stage blocks from the notes of the units. The units that run one after the other (the stages of a cut kernel, the
/// pieces of a chain) share one block. A unit that covers one run of a segmented input is an alternative of its dispatch
/// group, never a stage after another branch: its note is a block of its own, with its own scratch planes.
pub(super) fn blocks(pending: &[Pending]) -> Vec<StageBlock> {
    let mut sequence = StageBlock::default();
    let mut in_sequence = false;
    let mut alternatives = vec![];
    for unit in pending {
        let Some(note) = unit.note.as_ref() else {
            continue;
        };
        if is_own_block(unit, note) {
            let mut own = StageBlock {
                holder: Some(unit.member.name.clone()),
                ..StageBlock::default()
            };
            add(&mut own, note);
            alternatives.push(own);
        } else {
            in_sequence = true;
            add(&mut sequence, note);
        }
    }
    let mut out = alternatives;
    if in_sequence {
        out.insert(0, sequence);
    }
    out
}

/// Adds what one unit's note says to a block; a scratch plane two stages share is recorded once.
fn add(block: &mut StageBlock, note: &Note) {
    block.stages.extend(note.stage.clone());
    block.cells.extend(note.cells.iter().cloned());
    block.keyed.extend(note.keyed.iter().cloned());
    block.source = block.source.take().or_else(|| note.source.clone());
    for plane in &note.planes {
        if !block.team_planes.iter().any(|p| p.name == plane.name) {
            block.team_planes.push(plane.clone());
        }
    }
}

/// The scratch planes of a team stage as the answer records them. A partial sum is the build's precision, or the emulated
/// precision's own partial when the precision is emulated.
fn team_planes(team: Option<&TeamSpec>, emulated: bool) -> Vec<PlaneRecord> {
    let Some(spec) = team else { return vec![] };
    let keys = match &spec.grid {
        TeamGrid::Keys { keyed, .. } => Some(keyed_record(keyed)),
        _ => None,
    };
    let target = match &spec.grid {
        TeamGrid::Chunks { target } | TeamGrid::Targets { target } => Some(target.clone()),
        _ => None,
    };
    let dtype = |plane: &Plane| match (plane.dtype, emulated) {
        ("partial", true) => "emulated_partial",
        ("partial", false) => "real",
        (other, _) => other,
    };
    spec.planes
        .iter()
        .map(|plane| PlaneRecord {
            name: plane.name.clone(),
            dtype: dtype(plane).to_string(),
            size: plane.size,
            layout: None,
            keys: keys.clone().filter(|_| plane.unit == Unit::Key),
            per_target: (plane.unit == Unit::Target)
                .then(|| target.clone())
                .flatten(),
            once: plane.unit == Unit::Once,
            wide: false,
            fill: plane.fill,
        })
        .collect()
}

/// What the unit of a stage ranges over, as the answer records it. A stage over keys states a keyed plane that keeps its axes: a value
/// per key reads keyed planes that all keep those axes, so any one of them names the keys.
fn space_record(stage: &Stage, keyed: &[Keyed], kernel: &str) -> Result<StageSpace, Refusal> {
    Ok(match &stage.space {
        Space::Samples => StageSpace::Samples,
        Space::Run => StageSpace::Run,
        Space::Keys(kept) => {
            let plane = keyed.iter().find(|k| &k.kept == kept);
            let plane = plane.ok_or_else(|| {
                nib(format!(
                    "{kernel}: a stage over the keys {kept:?} that no keyed array the kernel folds keeps"
                ))
            })?;
            StageSpace::Keys(keyed_record(plane))
        }
    })
}

/// A keyed plane as the answer records it.
fn keyed_record(keyed: &Keyed) -> KeyedRecord {
    KeyedRecord {
        name: keyed.name.clone(),
        width: keyed.width,
        axes: keyed.kept.clone(),
        payload: keyed.payload.clone(),
    }
}

/// The team of a stage as the answer records it.
fn team_record(spec: &TeamSpec) -> TeamRecord {
    let keys = match &spec.grid {
        TeamGrid::Keys { keyed, groups } => Some(KeysGrid {
            groups: *groups,
            keyed: keyed_record(keyed),
        }),
        _ => None,
    };
    let scatter = match &spec.grid {
        TeamGrid::Chunks { target } => Some(("chunks", target)),
        TeamGrid::Targets { target } => Some(("targets", target)),
        _ => None,
    };
    let scatter = scatter.map(|(grid, target)| ScatterGrid {
        grid: grid.to_string(),
        target: target.clone(),
        status: (grid == "chunks").then(|| scatter::names(target)[3].clone()),
    });
    TeamRecord {
        threads: spec.threads,
        lanes: 1,
        warps: 1,
        keys,
        scatter,
    }
}

/// The slots of the input planes a team stage reads in place: each is bound as an argument of the stage.
fn read_slots(ctx: *mut Ctx, reads: &[u32]) -> Result<Vec<DeclaredSlot>, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { &*ctx };
    let missing =
        || fault("an array read in place with a role or a type the request does not know");
    reads
        .iter()
        .map(|&leaf| {
            let (role, node) = (
                context.str_field(leaf, "role").map_err(wing)?,
                &context.nodes[leaf as usize],
            );
            Ok(DeclaredSlot {
                role: *ROLES
                    .iter()
                    .find(|r| r.name() == role)
                    .ok_or_else(missing)?,
                name: context.str_field(leaf, "name").map_err(wing)?,
                dtype: dtype_named(&node.dtype).ok_or_else(missing)?,
                shape: node.shape.clone(),
                tag: node.tag.clone(),
                axes: super::axes_of(&raptor_ir::value::text_val(
                    &context.field(leaf, "axes").map_err(wing)?,
                )),
                zeroed: false,
                counts: None,
                like: None,
                facts: PlaneFacts::default(),
                winner_of: None,
                companion_of: None,
            })
        })
        .collect()
}

/// The writers' form of a team unit: a stage with calls is written from them, one that only copies is a plain body on a team. The
/// unit's team shape comes with it.
pub(super) fn team_form(
    spec: &TeamSpec,
    active: Option<Active>,
) -> Result<(Option<Form>, TeamShape), Refusal> {
    let shape = TeamShape {
        threads: spec.threads,
        warps: 1,
    };
    if spec.steps.is_empty() {
        return Ok((None, shape));
    }
    let mut steps = vec![];
    for step in &spec.steps {
        steps.push(Step {
            op: StepOp::named(step.op).ok_or_else(|| fault(format!("a team step {}", step.op)))?,
            n: step.n,
            k: step.k,
            m: step.m,
            max_chunks: step.max_chunks,
            planes: step.planes.clone(),
            key_axes: step.key_axes.as_ref().map(|axes| {
                axes.iter()
                    .map(|axis| KeyAxis {
                        extent: axis.extent,
                        stride: axis.stride,
                        kept: axis.kept,
                    })
                    .collect()
            }),
        });
    }
    let planes = spec
        .planes
        .iter()
        .map(|p| (p.name.clone(), p.size))
        .collect();
    let grid = match spec.grid {
        TeamGrid::Lanes => Grid::Lanes,
        TeamGrid::Keys { .. } => Grid::Keys,
        TeamGrid::Chunks { .. } => Grid::Chunks,
        TeamGrid::Targets { .. } => Grid::Targets,
    };
    let stage = TeamStage {
        grid,
        planes,
        reads: spec.reads.clone(),
        steps,
        active,
    };
    Ok((Some(Form::TeamStage(stage)), shape))
}

/// The companion pairs of the walk `walk`, as the IR's door answers them and the contract's check reads them.
fn companion_pairs(ctx: RxCtxPtr, walk: u32) -> Result<Vec<(String, String)>, Refusal> {
    let part = |held: Part| match held {
        Part::Absent => CompanionPart::Absent,
        Part::Number(n) => CompanionPart::Number(n),
        Part::Text(t) => CompanionPart::Text(t),
    };
    let parts = walk_accum_companions(ctx, walk)
        .map_err(|error| from_status(error.status, error.reason))?;
    names::companion_pairs(parts.into_iter().map(|(a, b)| (part(a), part(b))).collect())
}

#[cfg(test)]
mod tests {
    //! The source unit of a cut kernel is the caller's face of it: it lists the index set the stages read and marks it.
    use super::*;
    use crate::lower::request::Body as RequestBody;
    use raptor_ir::door::{rx_ctx_free, rx_ctx_new, RX_OK};

    /// The source unit of a kernel that reads one per-sample plane `x` and writes `y`, under the kind the JSON member `kind` states.
    fn source_under(kind: &str) -> UnitMeta {
        let ctx = rx_ctx_new();
        // SAFETY: `ctx` is the live context just made, and is not used after the free below.
        let context = unsafe { &mut *ctx };
        assert_eq!(
            unsafe { raptor_wings::declare::rw_declare_kinds(ctx) },
            RX_OK
        );
        let x = context
            .make(
                "Leaf",
                "f64",
                &[],
                None,
                &[],
                "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))",
            )
            .unwrap();
        let out = context
            .make(
                "Assign",
                "f64",
                &[],
                None,
                &[x],
                "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'))",
            )
            .unwrap();
        let request = KernelRequest::from_json(&format!(
            r#"{{"name": "k", "precision": "Float64", "target": "host", "kind": {kind}, "body": {{"Plain": {{"name": "k", "sinks": [{out}], "declared": [], "exempt": []}}}}}}"#
        ))
        .unwrap();
        let RequestBody::Plain(member) = &request.body else {
            panic!("a plain body");
        };
        let source = source_unit(ctx, &request, member, &BTreeSet::new()).unwrap();
        // SAFETY: `ctx` is the live context made above and is not used after.
        unsafe { rx_ctx_free(ctx) };
        source
    }

    /// The index of the slot of that name in the source unit.
    fn slot_of(source: &UnitMeta, name: &str) -> Option<usize> {
        source.body.slots.iter().position(|s| s.name == name)
    }

    #[test]
    fn a_compensation_plane_no_stage_declares_is_not_listed_by_the_source() {
        let ctx = rx_ctx_new();
        // SAFETY: `ctx` is the live context just made, and is not used after the free below.
        let context = unsafe { &mut *ctx };
        assert_eq!(
            unsafe { raptor_wings::declare::rw_declare_kinds(ctx) },
            RX_OK
        );
        let leaf = |context: &mut raptor_ir::record::Ctx, name: &str| {
            let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))");
            context
                .make("Leaf", "f64", &[], None, &[], &fields)
                .unwrap()
        };
        let x = leaf(context, "x");
        let sum = context
            .new_node(
                "SampleSum",
                "(('name', 'y'), ('value', #0), ('op', 'sum'))",
                &[x],
            )
            .unwrap();
        let key = context
            .make(
                "Leaf",
                "i64",
                &[],
                None,
                &[],
                "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'key'), ('quantity', None), ('wire_index', 1), ('sorted', False))",
            )
            .unwrap();
        let keyed = context
            .new_node(
                "Update",
                "(('name', 's'), ('value', #0), ('indices', (#1,)), ('op', 'add'), ('summation', 'compensated'), ('order', 'any'), ('conflict', 'unique'), ('returns_old', False), ('edge', 'unchecked'), ('axes', (('k', None),)))",
                &[x, key],
            )
            .unwrap();
        let copy = context
            .new_node("Assign", "(('name', 'z'), ('value', #0))", &[x])
            .unwrap();
        let request = KernelRequest::from_json(&format!(
            r#"{{"name": "k", "precision": "Float64", "target": "host", "kind": {{"guard": "Default", "active_set": false, "sink": "Plain"}}, "body": {{"Plain": {{"name": "k", "sinks": [{sum}, {keyed}], "declared": [{{"role": "PlaneOut", "name": "s_c", "dtype": "F64", "shape": [], "axes": [{{"label": "k"}}], "zeroed": true, "companion_of": "s"}}], "exempt": []}}}}}}"#
        ))
        .unwrap();
        let RequestBody::Plain(whole) = &request.body else {
            panic!("a plain body");
        };
        let without = Pending::of(
            &Member {
                sinks: vec![copy],
                declared: vec![],
                ..whole.clone()
            },
            None,
        );
        let with = Pending::of(whole, None);
        let index_width = request.kernel_index_width().unwrap();
        let unheld = unheld_compensations(ctx, whole, &[without], index_width).unwrap();
        let held = unheld_compensations(ctx, whole, &[with], index_width).unwrap();
        let all = source_unit(ctx, &request, whole, &BTreeSet::new()).unwrap();
        let source = source_unit(ctx, &request, whole, &unheld).unwrap();
        // SAFETY: `ctx` is the live context made above and is not used after.
        unsafe { rx_ctx_free(ctx) };
        // the plane of the sum over samples and the declared one of the keyed add
        assert_eq!(unheld.len(), 2);
        assert!(held.is_empty());
        assert!(slot_of(&source, "y").is_some() && slot_of(&source, "s").is_some());
        for plane in &unheld {
            assert!(slot_of(&all, plane).is_some());
            assert!(!source
                .body
                .slots
                .iter()
                .any(|slot| slot.name.starts_with(plane.as_str())));
        }
    }

    #[test]
    fn the_source_of_a_kernel_under_a_prefix_set_lists_the_count_and_marks_it_as_the_index_count() {
        let source = source_under(
            r#"{"guard": "Default", "active_set": false, "sink": "Plain", "samples": {"bits": 32, "prefix": true}}"#,
        );
        let launch = &source.launch;
        assert_eq!(launch.index_count_slot, slot_of(&source, "active_count"));
        assert!(launch.index_count_slot.is_some());
        assert_eq!(launch.index_map_slot, None);
        assert_eq!(slot_of(&source, "active_map"), None);
        assert_eq!(
            (launch.active_map_slot, launch.active_count_slot),
            (None, None)
        );
    }

    #[test]
    fn the_source_of_a_kernel_under_a_mapped_set_lists_the_map_and_the_count_and_marks_both_as_the_index_set(
    ) {
        let source = source_under(
            r#"{"guard": "Default", "active_set": false, "sink": "Plain", "samples": {"bits": 32, "prefix": false}}"#,
        );
        let launch = &source.launch;
        assert!(launch.index_map_slot.is_some());
        assert_eq!(launch.index_map_slot, slot_of(&source, "active_map"));
        assert_eq!(launch.index_count_slot, slot_of(&source, "active_count"));
        assert!(launch.index_count_slot.is_some());
        assert_eq!(
            (launch.active_map_slot, launch.active_count_slot),
            (None, None)
        );
    }

    #[test]
    fn the_source_of_a_kernel_without_an_index_set_lists_and_marks_none() {
        let source = source_under(r#"{"guard": "Default", "active_set": false, "sink": "Plain"}"#);
        let launch = &source.launch;
        assert_eq!(slot_of(&source, "active_count"), None);
        assert_eq!(
            (
                launch.index_map_slot,
                launch.index_count_slot,
                launch.active_map_slot,
                launch.active_count_slot
            ),
            (None, None, None, None)
        );
    }

    /// Oracle: the integer table (an unsigned plane of 32 bits holds at most 2^32 - 1, all ones; one of 64 bits has 64 one bits,
    /// which the wire's signed 64-bit fill reads as -1) and the specification (a winner plane holds sample numbers, unsigned).
    #[test]
    fn a_winner_plane_the_run_makes_is_its_own_unsigned_dtype_filled_with_all_ones() {
        let winner = DeclaredSlot {
            like: Some("y".into()),
            winner_of: Some("y".into()),
            ..DeclaredSlot::lookup("y_winner", Dtype::integer("uint32"))
        };
        let made = own_scratch(&winner).unwrap();
        assert_eq!(
            (made.dtype.as_str(), made.fill),
            ("uint32", Some(4_294_967_295))
        );
        let plain = DeclaredSlot {
            like: Some("y".into()),
            ..DeclaredSlot::lookup("y_count", Dtype::integer("int32"))
        };
        assert_eq!(own_scratch(&plain).unwrap().dtype, "int32");
        assert_eq!(own_scratch(&plain).unwrap().fill, None);
        let real = DeclaredSlot {
            dtype: Dtype::F64,
            ..winner
        };
        let why = own_scratch(&real).unwrap_err().reason;
        assert!(
            why.contains("y_winner") && why.contains("unsigned"),
            "{why}"
        );
        assert_eq!(WireDtype::Uint64.all_ones(), Some(-1));
        assert_eq!(WireDtype::Uint32.all_ones(), Some(i64::from(u32::MAX)));
        assert_eq!(WireDtype::Int32.all_ones(), None);
    }

    /// Oracle: the closed set of the wire: every dtype has one word, and the word reads back to it.
    #[test]
    fn every_wire_dtype_has_one_word_that_reads_back_to_it() {
        for dtype in WireDtype::ALL {
            assert_eq!(WireDtype::of_word(dtype.word()), Some(*dtype));
        }
        assert_eq!(WireDtype::of_word("uint"), None);
    }

    /// Oracle: the specification: a plane of sample numbers is uint32 at an index width of 32 bits and uint64 at 64.
    #[test]
    fn a_plane_of_sample_numbers_takes_the_unsigned_dtype_of_the_index_width() {
        let width = |bits| rcore::integers::IndexWidth::of_bits(bits).unwrap();
        assert_eq!(
            super::super::sample_plane(width(32)),
            Dtype::integer("uint32")
        );
        assert_eq!(
            super::super::sample_plane(width(64)),
            Dtype::integer("uint64")
        );
    }
}
