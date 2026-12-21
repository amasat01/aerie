//! The lowering: one request per kernel in, the units the kernel lowers to out. The caller's kernel is already in the context as
//! IR nodes; the request names its sinks and states what the IR cannot (kind, scalar, settings, the facts answer). The lowering
//! takes the canonical walk, reads the walk's arguments back, builds the writers' unit with the numbers of the target's card
//! (the build card each backend ships) and renders it. This module holds no code of the host library's table, so a second backend library can link it.
//!
//! Written so far: the plain kernel, a segmented or placed one, an active set, two paths, split stages with their team stages, a
//! chain of kernels (cut where the fusion rule of the build's target says) and fused lanes, for the host and the device target.
//! A library lowers for the one target it serves. A build over several libraries is lowered by the leader first (the device's
//! when there is one); its answer's `peer` record states the cut, and each other library lowers to it and refuses by name a cut
//! it cannot meet. `merge` joins the answers into the one a single library serving every target would give. The warp form is
//! written for a build with no target but a device, and a target the library does not serve is refused by its name.
mod active;
mod blocks;
pub mod boxed;
pub mod card;
mod chain;
pub mod derived;
pub mod describe;
pub mod events;
mod functions;
mod fused;
mod group;
pub mod image;
pub mod links;
mod merge;
pub mod meta_c;
mod meta_fill;
mod peer;
mod placed;
pub mod request;
mod request_members;
mod segment;
mod stage_block;
mod stages;
pub mod unit_meta;
mod warp;

pub use merge::merge;

use aether_contract::answer::read_render_facts;
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, fault, nib, not_written, Refusal};
use aether_contract::types::{
    Access, Active, Axis, Build, Dtype, Exports, Form, FusedLane, Kind, Machine, OneStep, Role,
    Scalar, Segment, SelectWeight, Slot, Unit, Walk, DEFAULT_ROWS,
};

use crate::backend::{unserved, Backend, InterchangedLoops, Writer};
use crate::facts::CardSet;
use aether_contract::names::extent_name;
use raptor_door::safe::RxCtxPtr;
use raptor_ir::canon::{Tt, WalkRes};
use raptor_ir::record::{Ctx, Fault};
use raptor_ir::value::{text_val, Val};
use raptor_wings::team::TeamSpec;
use raptor_wings::working_set::working_set_bytes;
use rcore::integers::IndexWidth;
use request::{dtype_named, ACCESSES, ROLES};
use request::{
    Body, DeclaredSlot, KernelAnswer, KernelRequest, Member, PlaneFacts, RelationKind, Settings,
    TargetText,
};
use request::{Steps, UnitAnswer, UnitSet, WideForm};

/// A unit waiting to be written: the body its walk is taken over and what the steps before the write have decided for it.
#[derive(Clone)]
pub(super) struct Pending {
    /// The body: name, sinks and how the walk is taken.
    pub member: Member,
    /// The run of a segmented input the unit covers.
    pub segment: Option<Segment>,
    /// The single step of a unit written as two paths.
    pub one_step: Option<Member>,
    /// The active set the unit runs over.
    pub active: Option<Active>,
    /// The lanes of a fused group the unit is written from.
    pub lanes: Option<Vec<FusedLane>>,
    /// Whether the unit may be written with a thread box.
    pub boxable: bool,
    /// What the answer's stage block says of the unit, when the unit is a stage of a cut or placed kernel.
    pub note: Option<stages::Note>,
    /// The team the unit runs on, when it is a team stage or a stage that copies operands into team scratch.
    pub team: Option<TeamSpec>,
    /// The warp per lane the unit is written as, when it is.
    pub warp: Option<warp::Warp>,
    /// The dispatch group a branch unit of a segmented split belongs to.
    pub group: Option<segment::Group>,
    /// The units of the segmented form of the unit's automatic group, when the request asked for them: the fused unit's record names
    /// them.
    pub auto_set: Option<segment::Group>,
    /// Whether the unit's text carries the library's self-check exports; a later unit of a table that has them already omits them.
    pub exports_block: bool,
}

/// A wing refusal as the refusal of the request.
pub(super) fn wing(why: Fault) -> Refusal {
    match why {
        Fault::Refused(reason) => bad(reason),
        other => fault(format!("wing: {other:?}")),
    }
}

// The plane a finishing kernel counts its finished samples in: the writers own its name.
pub(super) use aether_contract::names::FINISHED_PLANE;

/// The finished-count plane a body declares when any of its sinks finishes samples and it does not declare the plane yet: one
/// cell of the plane dtype that holds a sample number at the kernel's index width `width`.
pub(super) fn finished_slot(
    ctx: *mut Ctx,
    member: &Member,
    width: IndexWidth,
) -> Option<DeclaredSlot> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { &*ctx };
    let finishing = member.sinks.iter().any(|&sink| {
        context
            .table
            .is_a(context.nodes[sink as usize].class, "Finish")
    });
    let declared = member
        .declared
        .iter()
        .any(|slot| slot.name == FINISHED_PLANE);
    if !finishing || declared {
        return None;
    }
    Some(DeclaredSlot::lookup(FINISHED_PLANE, sample_plane(width)))
}

/// The element type of a plane that holds a sample number at the index width `width` (a winner plane, the finished count): the
/// integer table's unsigned plane row of that width, which every stated width has.
pub(super) fn sample_plane(width: IndexWidth) -> Dtype {
    Dtype::integer(width.sample_plane_dtype())
}

/// The bytes of one real of a scalar mode, the one place that says it. A banded kernel is placed and tiled as double
/// precision: the recorded units and the build this replaces read it so for wide placement and warp tiles. The one rule
/// that costed it as single precision (the fusion rule of a chain) is refused for a banded kernel instead.
pub(super) fn real_bytes(scalar: Scalar) -> i64 {
    match scalar {
        Scalar::Float32 => 4,
        Scalar::Float64 | Scalar::Banded => 8,
    }
}

/// Adds `slot` to `held`, each name once. A name held already with another role, type or shape is a conflict, returned
/// as the words that say what the two disagree on.
pub(super) fn merge_slot(held: &mut Vec<DeclaredSlot>, slot: DeclaredSlot) -> Result<(), String> {
    match held.iter().find(|other| other.name == slot.name) {
        None => held.push(slot),
        Some(other) if *other != slot => {
            return Err(format!(
                "slot {} is declared twice as {other:?} and as {slot:?}",
                slot.name
            ))
        }
        Some(_) => {}
    }
    Ok(())
}

/// Refuses a body whose forced access a merged unit would not carry: a forced access is a property of the whole walk and cannot
/// be kept for one part of a merge.
pub(super) fn carries_no_forced_access(body: &Member, what: &str) -> Result<(), Refusal> {
    match body.force {
        None => Ok(()),
        Some(_) => Err(not_written(format!(
            "{what} {} with a forced access",
            body.name
        ))),
    }
}

/// The exempt planes of the bodies of a merge that a unit over `sinks` and `declared` holds, each once. An exemption only acts
/// on a plane the unit's walk holds, so a plane that no node under the sinks carries and no slot declares needs none, and
/// leaving it out is exact.
pub(super) fn held_exempt(
    ctx: *mut Ctx,
    bodies: &[Member],
    sinks: &[u32],
    declared: &[DeclaredSlot],
) -> Result<Vec<String>, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let under = raptor_wings::stages::names_under(unsafe { &*ctx }, sinks).map_err(wing)?;
    Ok(keep_held(bodies, &under, declared))
}

/// The exempt planes of `bodies` that are among the names `under` the sinks or the `declared` slots, each once.
fn keep_held(bodies: &[Member], under: &[String], declared: &[DeclaredSlot]) -> Vec<String> {
    let mut held: Vec<String> = vec![];
    for plane in bodies.iter().flat_map(|body| &body.exempt) {
        let holds = under.contains(plane) || declared.iter().any(|slot| &slot.name == plane);
        if holds && !held.contains(plane) {
            held.push(plane.clone());
        }
    }
    held
}

/// Faults on units that share a name, which the lowering itself made (the caller's own names are checked when the request is read):
/// the answer names each unit, and the stage block and the caller key on it.
fn distinct_names(pending: &[Pending]) -> Result<(), Refusal> {
    let mut seen = std::collections::HashSet::new();
    match pending.iter().find(|unit| !seen.insert(&unit.member.name)) {
        Some(unit) => Err(fault(format!(
            "the lowering made two units named {} (a piece of a chain and a stage of another piece)",
            unit.member.name
        ))),
        None => Ok(()),
    }
}

/// One step of the pipeline: the pending units in, the pending units out. A step decides on `cards.deciding`.
type Step = fn(*mut Ctx, &KernelRequest, &Cards, Vec<Pending>) -> Result<Vec<Pending>, Refusal>;

/// The steps every request goes through, in order. A step that has nothing to decide for a unit passes it on.
const STEPS: [Step; 5] = [
    segment::split,
    blocks::plain,
    warp::slice,
    stages::split,
    active::set,
];

/// The steps of the cut: those of [`STEPS`] without the form only one target writes.
const CUT_STEPS: [Step; 4] = [segment::split, blocks::plain, stages::split, active::set];

/// The cards a request is lowered with: what the backend answers for the target it serves, and the numbers the steps decide on.
pub(crate) struct Cards {
    /// The backend's answers for the request.
    target: Box<dyn card::TargetCards>,
    /// The name the backend gives its target in answers and refusals.
    served_name: &'static str,
    /// The form of the artifact the backend builds for the request, in the backend's own word.
    artifact: Option<String>,
    /// The writer of the backend, which renders every unit of the request through the writer door.
    writer: Writer,
    /// The backend's answer to which loops of a walk the target runs interchanged.
    interchanged_loops: InterchangedLoops,
    /// The numbers the steps decide on: the backend's, laid over by the leader's when the library lowers beside one.
    deciding: card::BuildNumbers,
}

impl Cards {
    /// The cards the request needs, from the backend's data documents in `docs`.
    pub(crate) fn load<B: Backend>(
        backend: &B,
        request: &KernelRequest,
        docs: &CardSet,
    ) -> Result<Cards, Refusal> {
        let artifact = backend.artifact_form(request)?;
        let target = backend.cards(docs, request)?;
        let deciding = match &request.peer {
            Some((_, leader)) => peer::lay_over(target.deciding().clone(), &leader.numbers),
            None => target.deciding().clone(),
        };
        Ok(Cards {
            target,
            served_name: backend.target_id(),
            artifact,
            writer: backend.writer(),
            interchanged_loops: B::interchanged_loops,
            deciding,
        })
    }

    /// How the card runs a dense contraction of the request's scalar type; the plan's own choice when the card states none: the
    /// leader's, else `Gemm`.
    fn contraction_route(
        &self,
        request: &KernelRequest,
    ) -> Result<card::ContractionRoute, Refusal> {
        Ok(self
            .target
            .contraction_route(request.scalar)
            .unwrap_or(match &request.peer {
                Some((_, leader)) if leader.direct_contraction => card::ContractionRoute::Direct,
                _ => card::ContractionRoute::Gemm,
            }))
    }

    /// Refuses a `wide_form` value this library's own card does not build: the card of the step is the one that decides, whatever
    /// the card of a leader or a companion declares.
    fn refuse_unbuilt_wide_form(&self, request: &KernelRequest) -> Result<(), Refusal> {
        let word = match request.settings.wide_form {
            WideForm::Auto => "auto",
            WideForm::Thread => "thread",
            WideForm::Team => "team",
        };
        let builds = &self.target.deciding().wide_forms;
        if builds.iter().any(|held| held == word) {
            return Ok(());
        }
        Err(bad(format!(
            "wide_form \"{word}\" is not one the target \"{}\" builds: its card's wide_forms are [{}]",
            self.served_name,
            builds
                .iter()
                .map(|held| format!("\"{held}\""))
                .collect::<Vec<_>>()
                .join(", ")
        )))
    }

    /// Refuses a build setting the request states that neither the library's target declares nor, for a library that lowers beside
    /// a leader, the leader's target (the keys its peer record lists).
    fn refuse_undeclared_settings(&self, request: &KernelRequest) -> Result<(), Refusal> {
        let Json::Obj(stated) = request.settings.write() else {
            return Ok(());
        };
        let leader_declares = |key: &String| {
            request
                .peer
                .as_ref()
                .is_some_and(|(_, leader)| leader.settings.contains(key))
        };
        match stated
            .iter()
            .find(|(key, _)| !self.target.settings().contains(key) && !leader_declares(key))
        {
            Some((key, _)) => Err(bad(format!(
                "build settings key {key:?} is declared by none of the targets [{:?}]: the target's card names the setting keys it accepts",
                self.served_name
            ))),
            None => Ok(()),
        }
    }
}

/// Refuses a refine unit over a stop rule that cannot be refined.
fn refine_stop_rule(ctx: *mut Ctx, request: &KernelRequest) -> Result<(), Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    events::check_refine(unsafe { &*ctx }, request)
}

/// The answer to a request, from the kernel's IR in `ctx`, the library's facts answer for the request's target `facts` (no member
/// of the request) and the library's compiled data documents. A request with derived kernels is answered as one table: the units of
/// the kernel first, then those of each derived kernel in list order.
pub fn lower<B: Backend>(
    backend: &B,
    ctx: *mut Ctx,
    request_text: &str,
    facts: &str,
) -> Result<KernelAnswer, Refusal> {
    let mut request = KernelRequest::from_json(request_text)?;
    request.facts = facts.to_string();
    for derived in &mut request.derived {
        derived.request.facts = facts.to_string();
    }
    let docs = &CardSet::new(backend.documents());
    serves_all(backend, &request)?;
    scope(&request)?;
    known_sinks(ctx, &request)?;
    refine_stop_rule(ctx, &request)?;
    let cards = Cards::load(backend, &request, docs)?;
    cards.refuse_undeclared_settings(&request)?;
    cards.refuse_unbuilt_wide_form(&request)?;
    let mut units = kernel_units(ctx, &request, &cards, docs, request.exports_block)?;
    if !request.derived.is_empty() {
        units.extend(derived_units(ctx, &request, &cards, docs, &units)?);
    }
    meta_fill::unit_digests(&mut units);
    relations_name_planes(&request, &units)?;
    run_stores_name_planes(&request, &units)?;
    let address_bytes = address_bytes(&request)?;
    for unit in &mut units {
        unit.meta.address_bytes = address_bytes;
    }
    describe::fill(&request, &mut units);
    // the form's launch is in the description now; the answer's own text states it there only
    for unit in &mut units {
        unit.own_form = None;
    }
    let metas: Vec<&unit_meta::UnitMeta> = units.iter().map(|u| &u.meta).collect();
    peer::check_cut(&request, &metas)?;
    let meta_source = meta_c::source(&metas)?;
    let fusion = match request.body {
        Body::Chain(_) => Some(chain::fusion_row(&request, cards.target.as_ref(), docs)?),
        _ => None,
    };
    let direct = cards.contraction_route(&request)? == card::ContractionRoute::Direct;
    let peer = peer::record(
        &cards.deciding,
        fusion.as_ref(),
        (direct, cards.target.settings()),
        &metas,
    );
    Ok(KernelAnswer {
        working_set_bytes: working_set(ctx, &request, &cards)?,
        wide_class: cards.target.wide_class().map(String::from),
        steps_reverse: cards.target.steps_reverse(),
        dispatch_costs: cards.target.dispatch_costs(&request, docs)?,
        peer: Some(peer),
        build: request.build.clone(),
        machine: request.machine.as_ref().map(Json::to_text),
        builds: vec![],
        units,
        meta_source,
    })
}

/// Refuses a request that names a target the backend does not serve, naming the target and the library.
fn serves_all<B: Backend>(backend: &B, request: &KernelRequest) -> Result<(), Refusal> {
    if request.target == backend.target_id() {
        return Ok(());
    }
    Err(unserved(backend, &request.target))
}

/// The correction planes among `declared`: what a walk over every sink of the kernel states of the planes it declared.
pub(super) fn corrections(declared: &[DeclaredSlot]) -> Vec<DeclaredSlot> {
    declared
        .iter()
        .filter(|slot| slot.companion_of.is_some())
        .cloned()
        .collect()
}

/// The declared correction planes among `declared` whose compensated plane one of `sinks` writes: what a walk over those sinks alone
/// states of the planes the kernel declared.
pub(super) fn corrections_of(
    ctx: *mut Ctx,
    declared: &[DeclaredSlot],
    sinks: &[u32],
) -> Vec<DeclaredSlot> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { &*ctx };
    let written: Vec<String> = sinks
        .iter()
        .filter_map(|&sink| context.str_field(sink, "name").ok())
        .collect();
    declared
        .iter()
        .filter(|slot| {
            slot.companion_of
                .as_ref()
                .is_some_and(|of| written.contains(of))
        })
        .cloned()
        .collect()
}

/// The working-set figure of the request's body: the walk over every sink of its members (the kernel as the caller wrote it,
/// before any step rewrites it), counted by the wing under the deciding card's fold threshold and the settings' fold form, the
/// same two numbers the steps decide rolled sites with.
fn working_set(ctx: *mut Ctx, request: &KernelRequest, cards: &Cards) -> Result<i64, Refusal> {
    let members = match &request.body {
        Body::Plain(member) => std::slice::from_ref(member),
        Body::Chain(members) | Body::Fused(members) => members.as_slice(),
    };
    let sinks: Vec<u32> = members
        .iter()
        .flat_map(|m| m.sinks.iter().copied())
        .collect();
    let declared: Vec<DeclaredSlot> = members.iter().flat_map(|m| m.declared.clone()).collect();
    let whole = Member {
        name: request.name.clone(),
        declared: corrections(&declared),
        sinks,
        force: None,
        exempt: vec![],
    };
    let (walk, _) = canonical(ctx, &whole, request.kernel_index_width()?)?;
    let order = walk_of(ctx, walk)?.order.clone();
    let form = format!("{:?}", request.settings.fold_form).to_lowercase();
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let context = unsafe { &*ctx };
    working_set_bytes(context, &order, Some(cards.deciding.rolled_fold_min), &form).map_err(|why| {
        match why {
            Fault::Refused(reason) => bad(reason),
            other => fault(format!("working set: {other:?}")),
        }
    })
}

/// The C++ text of a set of units built into one library: the headers the exports block needs, the block once, and the library
/// record over all the units in the order given. The text of the units of one answer is `SET_HEADERS`, that answer's own exports
/// block (the one its first unit carries when asked with the block) and its `meta_source`. Two units of one name are refused, as is
/// an empty list; nothing is read from the environment: the sizes are the five stated or the ones the headers give.
pub fn set_text(input: &str) -> Result<String, Refusal> {
    let set = UnitSet::from_json(input)?;
    if set.units.is_empty() {
        return Err(bad("a unit set without a unit"));
    }
    for (at, unit) in set.units.iter().enumerate() {
        if let Some(first) = set.units[..at].iter().position(|u| u.name == unit.name) {
            return Err(bad(format!(
                "units {first} and {at} of the set are both named {}",
                unit.name
            )));
        }
    }
    let block = crate::writer_core::exports_block(set.exports)?;
    let units = in_table_numbers(&set);
    let meta = meta_c::source(&units.iter().collect::<Vec<_>>())?;
    Ok(format!("{SET_HEADERS}{block}{meta}"))
}

/// The units of `set` with the primal each derived record names numbered in the library's table: an answer states it within its own
/// units, and the table lists the answers one after another.
fn in_table_numbers(set: &UnitSet) -> Vec<unit_meta::UnitMeta> {
    let mut units = set.units.clone();
    let mut start = 0;
    for count in &set.answers {
        for unit in &mut units[start..start + count] {
            if let Some(derived) = unit.derived.as_mut() {
                derived.of_unit += start;
            }
        }
        start += count;
    }
    units
}

/// The headers the exports block of a set text needs, which a unit text has from its own prelude.
pub const SET_HEADERS: &str = "#include \"plugin/gref_layout.h\"\n";

/// The units of the kernels derived from the request's kernel, each lowered as a kernel of its own over the shared IR with the
/// request's settings, its self-check exports omitted, and its stated facts resolved against the units lowered before it.
fn derived_units(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    docs: &CardSet,
    primal: &[UnitAnswer],
) -> Result<Vec<UnitAnswer>, Refusal> {
    let planned_primal = segment::planned(primal, &request.name)?;
    let mut all: Vec<UnitAnswer> = vec![];
    let mut twin_at: Option<usize> = None;
    for kernel in &request.derived {
        let sub = kernel.request.clone();
        let mut units = kernel_units(ctx, &sub, cards, docs, false)?;
        if (primal.len() > 1 || units.len() > 1) && kernel.role != unit_meta::DerivedRole::StepVjp {
            return Err(not_written(format!(
                "derived kernel {}: the role {:?} over a kernel that lowers to several units; only a step vjp is written",
                kernel.name(),
                kernel.role
            )));
        }
        let at = primal.len() + all.len();
        let twin = twin_at.map(|i| &all[i - primal.len()].meta);
        let context = derived::Context {
            primal: &planned_primal,
            of_unit: 0,
            twin,
        };
        // a reverse cut into stages is stated against its lister, any other kernel against the unit its plan runs
        let own = match is_cut(&units, kernel.role) {
            true => std::borrow::Cow::Borrowed(&units[0].meta),
            false => segment::planned(&units, kernel.name())?,
        };
        let resolved = derived::resolve(&kernel.stated(), &own, &context)?;
        units[0].meta.derived = Some(resolved);
        if matches!(
            kernel.role,
            unit_meta::DerivedRole::Tape | unit_meta::DerivedRole::TapeFused
        ) {
            twin_at = Some(at);
        }
        all.extend(units);
    }
    let mut seen = std::collections::HashSet::new();
    let names = primal
        .iter()
        .map(|u| (u.meta.name.clone(), None))
        .chain(all.iter().map(|u| {
            (
                u.meta.name.clone(),
                u.meta.derived.as_ref().map(|d| d.role as i32),
            )
        }));
    for key in names {
        if !seen.insert(key.clone()) {
            return Err(fault(format!(
                "the lowering made two units named {} with one role",
                key.0
            )));
        }
    }
    Ok(all)
}

/// Whether `units` are a reverse of one step cut into stages: the entry-less unit that lists the stages first, then the stages. The
/// runtime runs that form of a step reverse (it makes the planes the stages share), and its derived record is the lister's.
fn is_cut(units: &[UnitAnswer], role: unit_meta::DerivedRole) -> bool {
    role == unit_meta::DerivedRole::StepVjp && segment::lists_stages(units)
}

/// The units one kernel lowers to, with their meta; the first kernel of a table keeps the self-check exports in its texts, the
/// later ones omit them.
fn kernel_units(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    docs: &CardSet,
    exports_block: bool,
) -> Result<Vec<UnitAnswer>, Refusal> {
    let mut pending = match &request.body {
        Body::Plain(member) => vec![Pending::of(member, request.one_step.as_ref())],
        Body::Chain(members) => {
            chain::expand(ctx, request, members, (cards.target.as_ref(), docs))?
        }
        Body::Fused(lanes) => vec![fused::expand(
            ctx,
            lanes,
            &request.name,
            request.kernel_index_width()?,
        )?],
    };
    for unit in &mut pending {
        for body in std::iter::once(&mut unit.member).chain(unit.one_step.as_mut()) {
            body.declared
                .extend(finished_slot(ctx, body, request.kernel_index_width()?));
            body.declared
                .extend(group::plane_slots(ctx, &body.sinks, request.scalar)?);
        }
    }
    // the cut is made without the form only this library's target writes; the form is applied over the same units for the text
    let cut = request
        .build_writers()?
        .own_warp_form
        .then(|| pending.clone());
    for step in STEPS {
        pending = step(ctx, request, cards, pending)?;
    }
    let cut = match cut {
        Some(mut cut) if pending.iter().any(|unit| unit.warp.is_some()) => {
            for step in CUT_STEPS {
                cut = step(ctx, request, cards, cut)?;
            }
            Some(cut)
        }
        _ => None,
    };
    distinct_names(&pending)?;
    for unit in &mut pending {
        unit.exports_block = exports_block;
    }
    let mut units = match cut {
        None => written(ctx, request, cards, pending)?,
        Some(cut) => formed(ctx, request, cards, (cut, pending), exports_block)?,
    };
    if let Some(sweep) = segment::sweep_request(ctx, request)? {
        units.extend(kernel_units(ctx, &sweep, cards, docs, exports_block)?);
    }
    Ok(units)
}

/// The units of `pending` written, and the stage blocks of the cut they make.
fn written(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    pending: Vec<Pending>,
) -> Result<Vec<UnitAnswer>, Refusal> {
    let blocks = stages::blocks(&pending);
    let mut units = pending
        .into_iter()
        .map(|unit| write(ctx, request, cards, unit))
        .collect::<Result<Vec<_>, _>>()?;
    for block in &blocks {
        meta_fill::stages(&mut units, block, cards.deciding.scatter_max_chunks)?;
    }
    Ok(units)
}

/// The units of the cut, with the text of each unit this library writes in a form of its own. The cut's meta and slots stay the
/// shared ones: the text of the form binds every slot of the cut (one it does not read stays bound, unread), so the one slot table
/// serves both; the launch the form fixes is the record of this library's target, and its block stays the unit's for the runtime.
fn formed(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    (cut, own): (Vec<Pending>, Vec<Pending>),
    exports_block: bool,
) -> Result<Vec<UnitAnswer>, Refusal> {
    if cut.len() != own.len() {
        return Err(fault(
            "the form of a unit changed the number of units the cut lists",
        ));
    }
    let mut cut = cut;
    let mut forms = vec![];
    for (shared, mine) in cut.iter_mut().zip(own) {
        let Some(warp) = mine.warp.clone() else {
            forms.push(None);
            continue;
        };
        let mut mine = mine;
        // the slots the cut binds that the form's own walk does not read (the scratch planes of a placement): the text binds them
        // too, so its entry takes the handles of the cut's slot table in that table's order
        let width = request.kernel_index_width()?;
        let held = leaf_slots(ctx, canonical(ctx, &mine.member, width)?.0)?;
        let unread: Vec<_> = leaf_slots(ctx, canonical(ctx, &shared.member, width)?.0)?
            .into_iter()
            .filter(|slot| {
                !held
                    .iter()
                    .any(|own| (own.role, &own.name) == (slot.role, &slot.name))
            })
            .collect();
        mine.member.declared.extend(unread);
        let text = write(ctx, request, cards, mine)?;
        forms.push(Some((text, warp.own_form())));
    }
    for unit in &mut cut {
        unit.exports_block = exports_block;
    }
    let mut units = written(ctx, request, cards, cut)?;
    for (unit, form) in units.iter_mut().zip(forms) {
        if let Some((text, own_form)) = form {
            unit.texts = text.texts;
            unit.defines = text.defines;
            unit.meta.targets = text.meta.targets;
            unit.meta.launch.block = text.meta.launch.block;
            unit.own_form = Some(own_form);
        }
    }
    Ok(units)
}

impl Pending {
    /// A unit written from one body (and the single step beside it) as a plain loop, with a thread box where the facts allow.
    pub(super) fn of(member: &Member, one_step: Option<&Member>) -> Pending {
        Pending {
            member: member.clone(),
            segment: None,
            one_step: one_step.cloned(),
            active: None,
            lanes: None,
            boxable: true,
            note: None,
            team: None,
            warp: None,
            group: None,
            auto_set: None,
            exports_block: true,
        }
    }
}

/// The single step of a two-path unit: its sinks and the walk its own arguments make.
fn single_step(ctx: *mut Ctx, step: &Member, width: IndexWidth) -> Result<OneStep, Refusal> {
    let (walk, _) = canonical(ctx, step, width)?;
    Ok(OneStep {
        sinks: step.sinks.clone(),
        walk: Some(typed_walk(ctx, walk)?),
    })
}

/// Writes one pending unit for every target of the request: its walk once, then per target its writer unit, its box and its text.
fn write(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    pending: Pending,
) -> Result<UnitAnswer, Refusal> {
    let (walk, digest) = canonical(ctx, &pending.member, request.kernel_index_width()?)?;
    let texts = vec![write_target(ctx, request, cards, &pending, walk)?];
    let defines = fast_entry_defines(
        request.settings.fast_entries,
        texts.iter().map(|t| t.text.as_str()),
    );
    let (meta, contraction) = meta_fill::unit(&meta_fill::Parts {
        ctx,
        request,
        card: &cards.deciding,
        image: cards.target.image(),
        artifact: cards.artifact.as_deref(),
        pending: &pending,
        walk,
        digest: &digest,
        typed: &typed_walk(ctx, walk)?,
        texts: &texts,
        route: cards.contraction_route(request)?,
        defines: &defines,
    })?;
    Ok(UnitAnswer {
        own_form: None,
        texts,
        meta,
        defines: defines
            .into_iter()
            .map(|define| (cards.served_name.to_string(), define))
            .collect(),
        contraction,
        description: None,
    })
}

/// The macro a device text gates its fast entry points behind.
const FAST_ENTRIES_MACRO: &str = "HAWK_FAST_ENTRIES";

/// The defines the settings put on the compile of a unit's texts: the fast-entry macro once for each text that gates code behind
/// it, when the build asks for the fast entries.
fn fast_entry_defines<'a>(asked: bool, texts: impl Iterator<Item = &'a str>) -> Vec<String> {
    if !asked {
        return vec![];
    }
    texts
        .filter(|text| text.contains(FAST_ENTRIES_MACRO))
        .map(|_| format!("{FAST_ENTRIES_MACRO}=1"))
        .collect()
}

/// The text of one pending unit for one target, from its walk: the writer unit, its thread box and the target's writer.
fn write_target(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &Cards,
    pending: &Pending,
    walk: u32,
) -> Result<TargetText, Refusal> {
    let mut unit = unit_of(request, &pending.member, typed_walk(ctx, walk)?, cards);
    // a set has one host library, so its block is in the set text; a device unit's image is a module of its own and keeps its block
    if !pending.exports_block && !request.build_writers()?.own_unit_image {
        unit.exports = Exports::Text(String::new());
    }
    unit.functions = functions::table(ctx, walk, cards.served_name)?;
    unit.planed_scratch =
        group::planed_names(ctx, &pending.member.sinks, request.scalar, &cards.deciding)?;
    unit.segment = pending.segment.clone();
    unit.one_step = pending
        .one_step
        .as_ref()
        .map(|step| single_step(ctx, step, request.kernel_index_width()?))
        .transpose()?;
    unit.active = pending.active.clone();
    if let Some(spec) = &pending.team {
        let (form, shape) = stages::team_form(spec, pending.active.clone())?;
        if spec.grid != raptor_wings::team::Grid::Lanes {
            // a stage over keys reads the active set itself; its launch takes none
            unit.active = None;
        }
        unit.form = form.unwrap_or(Form::Plain);
        unit.team = Some(shape);
    }
    if let Some(lanes) = &pending.lanes {
        unit.form = Form::Fused(lanes.clone());
    }
    if pending
        .note
        .as_ref()
        .is_some_and(|note| note.stage.space == stage_block::StageSpace::Run)
    {
        unit.form = Form::Once;
    }
    if let Some(warp) = &pending.warp {
        warp.shape(&mut unit);
    }
    if pending.boxable {
        let walked = unit
            .walk
            .as_ref()
            .ok_or_else(|| fault("a unit without a walk"))?;
        let box_lanes = cards.target.box_lanes();
        unit.thread_box =
            boxed::thread_box(ctx, request, &pending.member.sinks, walked, box_lanes)?;
    }
    survives_the_wire(&unit)?;
    let json = with_facts(&unit, request.own_facts()?)?;
    let [text, body, entry, facts] = cards.writer.render(door_ctx(ctx), walk, json.as_bytes())?;
    let (meta, facts) = read_render_facts(&facts)?;
    Ok(TargetText {
        key: cards.served_name.to_string(),
        text,
        body,
        entry,
        facts,
        mode: meta.mode,
        vectorised: meta.vectorised,
        thread_box: meta.thread_box.filter(|b| b.axis.is_some()),
    })
}

/// Every plane of the kernel: the planes the request plans, the slots its bodies declare and the slots its units bind.
fn kernel_planes<'a>(request: &'a KernelRequest, units: &'a [UnitAnswer]) -> Vec<&'a str> {
    let mut members = vec![];
    members_of(request, &mut members);
    let declared = members
        .into_iter()
        .flat_map(|m| &m.declared)
        .map(|s| s.name.as_str());
    let bound = units
        .iter()
        .flat_map(|u| &u.meta.body.slots)
        .map(|s| s.name.as_str());
    request
        .planes
        .iter()
        .map(String::as_str)
        .chain(declared)
        .chain(bound)
        .collect()
}

/// Refuses a relation whose plane the kernel does not have (not declared, not planned by the request and bound by no unit) and
/// a relation of no name: `of` is the name of the plane the relation's plane is of, which a derived kernel need not bind. The next
/// value a reverse kernel's cotangent arrives at is named by that cotangent's relation, and the kernel need not bind it either.
fn relations_name_planes(request: &KernelRequest, units: &[UnitAnswer]) -> Result<(), Refusal> {
    let known = kernel_planes(request, units);
    for relation in &request.relations {
        let arrived_at = relation.kind == RelationKind::Next
            && request.relations.iter().any(|r| {
                r.kind == RelationKind::Cotangent
                    && r.of == relation.plane
                    && known.contains(&r.plane.as_str())
            });
        if !known.contains(&relation.plane.as_str()) && !arrived_at {
            return Err(bad(format!(
                "lower: the relation names plane '{}', which is no plane of the kernel",
                relation.plane
            )));
        }
        if relation.of.is_empty() {
            return Err(bad(format!(
                "lower: the relation of plane '{}' names no plane it is of",
                relation.plane
            )));
        }
    }
    Ok(())
}

/// Refuses a `run_stores` name that is empty or that no plane of the kernel is (not planned, not declared, bound by no unit): a
/// plane the walk writes is the kernel's though the request neither lists nor declares it.
fn run_stores_name_planes(request: &KernelRequest, units: &[UnitAnswer]) -> Result<(), Refusal> {
    let known = kernel_planes(request, units);
    for name in &request.run_stores {
        if name.is_empty() {
            return Err(bad("request key run_stores names no plane"));
        }
        if !known.contains(&name.as_str()) {
            return Err(bad(format!(
                "request key run_stores names {name:?}, which is no plane of the kernel"
            )));
        }
    }
    Ok(())
}

/// The bytes of the address type the request's units are compiled with: 8 when the request states `index_width` 64, else the width
/// `rcore::integers::address_bits_for` states for the largest element count the request names (a plane's extents with its axes,
/// the lane space, or the steps of a launch). A request that states 32 while a count needs 64 is refused, naming that count.
fn address_bytes(request: &KernelRequest) -> Result<i32, Refusal> {
    let product = |extents: &mut dyn Iterator<Item = i64>| {
        extents.fold(1u64, |count, e| {
            count.saturating_mul(e.max(1).unsigned_abs())
        })
    };
    let mut members = vec![];
    members_of(request, &mut members);
    let planes = members.iter().flat_map(|m| &m.declared).map(|slot| {
        let axes = slot.axes.iter().filter_map(|axis| axis.extent);
        (
            format!("plane {}", slot.name),
            product(&mut slot.shape.iter().copied().chain(axes)),
        )
    });
    let lanes = product(&mut request.lane_space.iter().filter_map(|axis| axis.extent));
    let steps = match request.steps {
        Some(Steps::Fixed(n) | Steps::Auto { max: n }) => n.unsigned_abs(),
        None => 0,
    };
    let counts = planes.chain([
        ("lane space".to_string(), lanes),
        ("steps".to_string(), steps),
    ]);
    let (largest_of, largest) = counts.max_by_key(|(_, count)| *count).unwrap_or_default();
    let needed = rcore::integers::address_bits_for(largest) / 8;
    match request.index_width.map(IndexWidth::bits) {
        Some(64) => Ok(8),
        Some(bits) if needed > 4 => Err(bad(format!(
            "request key index_width: {bits} is stated but the {largest_of} has {largest} elements, which needs a 64-bit index"
        ))),
        _ => Ok(i32::try_from(needed).unwrap_or(8)),
    }
}

/// Every body the request writes: its own bodies, then those of each derived kernel; the lowering indexes the nodes they name.
fn members_of<'a>(request: &'a KernelRequest, out: &mut Vec<&'a Member>) {
    match &request.body {
        Body::Plain(member) => out.push(member),
        Body::Chain(members) | Body::Fused(members) => out.extend(members),
    }
    out.extend(&request.one_step);
    for derived in &request.derived {
        members_of(&derived.request, out);
    }
}

/// Refuses a sink handle that is no node of the context, in the request's bodies and in those of its derived kernels: the request
/// names the nodes it writes, and the lowering indexes them.
fn known_sinks(ctx: *mut Ctx, request: &KernelRequest) -> Result<(), Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here.
    let nodes = unsafe { ctx.as_ref() }
        .ok_or_else(|| fault("a null context"))?
        .nodes
        .len();
    let mut members = Vec::new();
    members_of(request, &mut members);
    for member in members {
        if let Some(sink) = member.sinks.iter().find(|&&sink| sink as usize >= nodes) {
            return Err(bad(format!(
                "request key sinks: node {sink} of {:?} is not in the context ({nodes} nodes)",
                member.name
            )));
        }
    }
    Ok(())
}

/// Refuses by name what the written shapes do not cover: a request without a target, and a banded kernel (one with cells) for the
/// host, because cells are written for device execution paths only.
fn scope(request: &KernelRequest) -> Result<(), Refusal> {
    if let Some(own) = request.companions.iter().find(|c| **c == request.target) {
        return Err(bad(format!(
            "companions: {own:?} is served by this library, which lists only the others"
        )));
    }
    let named =
        std::iter::once(request.name.as_str()).chain(request.derived.iter().map(|d| d.name()));
    for name in named {
        if request
            .reserved_names
            .iter()
            .any(|reserved| reserved == name)
        {
            return Err(bad(format!(
                "{name:?}: the name is reserved for the runtime's own units; name the kernel otherwise"
            )));
        }
    }
    if request.scalar == Scalar::Banded && !request.build_writers()?.own_banded {
        return Err(bad(format!(
            "{:?}: banded runs on device execution paths; on the host use float64 (target 'host' is not a device)",
            request.name
        )));
    }
    Ok(())
}

/// The refusal a failed walk stands for: a construct the core refuses is not written, a bad argument is a bad request.
fn walk_refusal(why: Fault) -> Refusal {
    match why {
        Fault::Refused(reason) => nib(reason),
        Fault::BadArg(reason) => bad(reason),
        other => fault(format!("walk: {other:?}")),
    }
}

/// The IR core's slot key and type of a declared slot.
fn declared_leaf(slot: &DeclaredSlot) -> ((String, String), Tt) {
    (
        (slot.role.name().into(), slot.name.clone()),
        Tt {
            dtype: slot.dtype.name().into(),
            shape: slot.shape.clone(),
            tag: slot.tag.clone(),
            axes: axes_text(&slot.axes),
        },
    )
}

/// The axes of a plane from the text a type states them in (empty text: none).
fn axes_of(text: &str) -> Vec<request::LaneAxis> {
    let Ok(Val::Tuple(declared)) = raptor_ir::value::parse(text) else {
        return vec![];
    };
    declared
        .iter()
        .filter_map(|axis| match axis {
            Val::Tuple(pair) => match pair.as_slice() {
                [Val::Str(label), extent] => Some(request::LaneAxis {
                    label: Some(label.clone()),
                    extent: match extent {
                        Val::Int(n) => i64::try_from(*n).ok(),
                        _ => None,
                    },
                }),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// An axis as the writers state it.
fn axis_of(axis: &request::LaneAxis) -> Axis {
    Axis {
        label: axis.label.clone().unwrap_or_default(),
        extent: axis.extent,
    }
}

/// The axis list of a declared plane in the text the digest states it in: a tuple of `(label, extent)` pairs, an extent
/// known at run time being `None`; empty for a plane declared without axes.
fn axes_text(axes: &[request::LaneAxis]) -> String {
    if axes.is_empty() {
        return String::new();
    }
    let pair = |a: &request::LaneAxis| {
        Val::Tuple(vec![
            Val::Str(a.label.clone().unwrap_or_default()),
            a.extent.map_or(Val::None, |n| Val::Int(i128::from(n))),
        ])
    };
    text_val(&Val::Tuple(axes.iter().map(pair).collect()))
}

/// The pairs (plane of winner lanes, plane it ranks) of `declared`, each once: a plane that is declared under two roles (it is
/// read and written by the stages of one kernel) is still one ranking.
pub(super) fn ranked_pairs(declared: &[DeclaredSlot]) -> Vec<(String, String)> {
    stated_pairs(declared, |slot| slot.winner_of.as_ref())
}

/// The pairs (correction plane, plane it corrects) of `declared`, each once.
pub(super) fn corrected_pairs(declared: &[DeclaredSlot]) -> Vec<(String, String)> {
    stated_pairs(declared, |slot| slot.companion_of.as_ref())
}

/// The pairs (slot name, the plane `related` names) of the slots that name one, each once.
fn stated_pairs(
    declared: &[DeclaredSlot],
    related: fn(&DeclaredSlot) -> Option<&String>,
) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = vec![];
    for slot in declared {
        if let Some(other) = related(slot) {
            let pair = (slot.name.clone(), other.clone());
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
    }
    pairs
}

/// The refusal the IR door's `status` to the call `what` stands for, with the reason the door states for it in `ctx`; a status
/// without a stated reason (no context to hold one) is named with the call and the status.
pub fn door_refusal(ctx: *mut Ctx, what: &str, status: std::ffi::c_int) -> Refusal {
    let error = raptor_door::safe::failed(door_ctx(ctx), status);
    let reason = match error.reason.as_str() {
        "" => format!("{what}: the IR door answered status {status} and stated no reason"),
        _ => error.reason,
    };
    aether_contract::refuse::from_status(error.status, reason)
}

/// The context as the door's safe reads and the writers take it.
pub(crate) fn door_ctx(ctx: *mut Ctx) -> RxCtxPtr {
    // SAFETY: every context the lowering holds is a live one its caller made with `rx_ctx_new` and frees only after the call.
    unsafe { RxCtxPtr::new(ctx.cast()) }
}

/// The kernel's canonical walk over the member's sinks and declared slots (the wing adds the companion, finished-count and
/// branch-mix slots) at the kernel's index width, and the walk's digest.
fn canonical(ctx: *mut Ctx, member: &Member, width: IndexWidth) -> Result<(u32, String), Refusal> {
    let declared = raptor_ir::canon::Declared {
        slots: member.declared.iter().map(declared_leaf).collect(),
        zeroed: member
            .declared
            .iter()
            .filter(|slot| slot.zeroed)
            .map(|slot| (slot.role.name().to_string(), slot.name.clone()))
            .collect(),
        counts: member
            .declared
            .iter()
            .filter_map(|slot| Some((slot.name.clone(), slot.counts.clone()?)))
            .collect(),
        winners: ranked_pairs(&member.declared),
        // the wing adds the companion planes of the sums over samples, each stated with the sum it belongs to
        companions: corrected_pairs(&member.declared),
        index_width: Some(width),
    };
    let force = member.force.map(|a| a.name());
    // SAFETY: `ctx` is the live context the caller holds; nothing else reads it during the call.
    let context = unsafe { &mut *ctx };
    let walk =
        raptor_wings::cells::kernel_walk(context, &member.sinks, &declared, force, &member.exempt)
            .map_err(walk_refusal)?;
    let digest = context.walk(walk).map_err(walk_refusal)?.digest.clone();
    Ok((walk, digest))
}

/// The walk the context holds under the handle `walk`.
pub(super) fn walk_of<'a>(ctx: *mut Ctx, walk: u32) -> Result<&'a WalkRes, Refusal> {
    // SAFETY: `ctx` is the live context the caller holds; it is only read here and outlives the lowering step.
    unsafe { &*ctx }.walk(walk).map_err(walk_refusal)
}

/// The walk's leaves read back as slots, in argument order: each with its role, name, element type, shape and tag.
fn leaf_slots(ctx: *mut Ctx, walk: u32) -> Result<Vec<DeclaredSlot>, Refusal> {
    let shape = || fault("a walk leaf with a role or an element type this library does not know");
    let read = walk_of(ctx, walk)?;
    let zeroed = &read.zeroed;
    read.leaves
        .iter()
        .map(|((role, name), ttype)| {
            Ok(DeclaredSlot {
                role: *ROLES.iter().find(|r| r.name() == role).ok_or_else(shape)?,
                name: name.clone(),
                dtype: dtype_named(&ttype.dtype).ok_or_else(shape)?,
                shape: ttype.shape.clone(),
                tag: ttype.tag.clone(),
                axes: axes_of(&ttype.axes),
                zeroed: zeroed.contains(&(role.clone(), name.clone())),
                counts: read
                    .counts
                    .iter()
                    .find(|(count, _)| count == name)
                    .map(|(_, of)| of.clone()),
                like: None,
                facts: PlaneFacts::default(),
                winner_of: read
                    .winners
                    .iter()
                    .find(|(winner, _)| winner == name)
                    .map(|(_, of)| of.clone()),
                companion_of: read
                    .companions
                    .iter()
                    .find(|(companion, _)| companion == name)
                    .map(|(_, of)| of.clone()),
            })
        })
        .collect()
}

/// The names of the planes whose launch-start value the walk reads.
fn prior_reads(ctx: *mut Ctx, walk: u32) -> Result<Vec<String>, Refusal> {
    Ok(walk_of(ctx, walk)?.prior.clone())
}

/// The walk's arguments, access class and finish, read back as the writers' typed walk.
fn typed_walk(ctx: *mut Ctx, walk: u32) -> Result<Walk, Refusal> {
    let leaves = leaf_slots(ctx, walk)?;
    let mut slots: Vec<Slot> = leaves
        .iter()
        .enumerate()
        .map(|(index, slot)| Slot {
            role: slot.role,
            name: slot.name.clone(),
            dtype: slot.dtype.clone(),
            shape: slot.shape.clone(),
            index: index as i64,
            axes: (!slot.axes.is_empty()).then(|| slot.axes.iter().map(axis_of).collect()),
            zeroed: slot.zeroed,
        })
        .collect();
    // each runtime axis of a plane reaches the entry as one more argument, which the runtime fills from the bound array
    for plane in &leaves {
        for axis in plane.axes.iter().filter(|a| a.extent.is_none()) {
            let label = axis.label.clone().unwrap_or_default();
            slots.push(Slot {
                role: Role::Extent,
                name: extent_name(&plane.name, &label),
                dtype: Dtype::integer("i64"),
                shape: vec![],
                index: slots.len() as i64,
                axes: None,
                zeroed: false,
            });
        }
    }
    let read = walk_of(ctx, walk)?;
    let access: Access = *ACCESSES
        .iter()
        .find(|a| a.name() == read.access)
        .ok_or_else(|| fault(format!("a walk with the access class {}", read.access)))?;
    Ok(Walk {
        access,
        finish: read.finish.clone(),
        slots,
    })
}

/// The writers' unit for a plain kernel on the served target, with a machine that `with_facts` replaces.
fn unit_of(request: &KernelRequest, member: &Member, walk: Walk, cards: &Cards) -> Unit {
    let settings = &request.settings;
    Unit {
        name: member.name.clone(),
        scalar: request.scalar,
        kind: Kind {
            guard: request.kind.guard.clone(),
            lanes: request.kind.lanes.is_some(),
            sink: request.kind.sink.clone(),
        },
        form: Form::Plain,
        sinks: member.sinks.clone(),
        walk: Some(walk),
        active: None,
        segment: None,
        thread_box: None,
        one_step: None,
        rows: DEFAULT_ROWS,
        team: None,
        build: build_of(settings, cards),
        machine: Machine {
            isa: None,
            vector_isa: None,
            exact_libm: false,
            routed_pow: false,
            caches: None,
            select_weight: SelectWeight {
                float64: None,
                float32: None,
            },
        },
        exports: settings.exports.map_or(Exports::Derived, Exports::Sizes),
        literal_table: settings.literal_table,
        functions: None,
        planed_scratch: vec![],
    }
}

/// The build's numbers: the numbers of the served target's card with the caller's settings laid over them.
fn build_of(settings: &Settings, cards: &Cards) -> Build {
    Build {
        fold_form: settings.fold_form,
        warps: settings.warps,
        launch_bounds: settings.launch_bounds,
        fold_k: settings.fold_rows.filter(|k| *k != 0),
        ..cards.target.numbers()
    }
}

/// Refuses a unit that its own wire text does not give back unchanged: the writers read that text, so a unit the wire alters
/// would be written as a different one.
fn survives_the_wire(unit: &Unit) -> Result<(), Refusal> {
    match Unit::from_json(&unit.to_json())? {
        read_back if read_back == *unit => Ok(()),
        _ => Err(fault(
            "a unit that its wire text does not give back unchanged",
        )),
    }
}

/// The unit's contract JSON with its machine member replaced by the facts answer (less the architecture and the compile commands).
fn with_facts(unit: &Unit, facts: &str) -> Result<String, Refusal> {
    let mut top = Contract::parse(&unit.to_json())?.0;
    let mut machine = Contract::parse(facts)?.0;
    if let aether_contract::json::Json::Obj(stated) = &mut machine {
        // the architecture and the library's writer are the lowering's to read: the writers' machine record is closed, so none of them may
        // reach it
        stated.retain(|(key, _)| {
            !["device_arch", "device_build", "host_build", "writer"].contains(&key.as_str())
        });
    }
    let aether_contract::json::Json::Obj(members) = &mut top else {
        return Err(fault("a unit that is not an object"));
    };
    let slot = members
        .iter_mut()
        .find(|(key, _)| key == "machine")
        .ok_or_else(|| fault("a unit without a machine member"))?;
    slot.1 = machine;
    Ok(top.to_text())
}

#[cfg(test)]
mod tests {
    //! The scalar width has one answer, a merge that would drop something is refused by name, and the fast-entry setting becomes
    //! the macro of the texts that gate on it.
    use super::*;

    use crate::testing::{TestDevice, TestHost};

    #[test]
    fn the_fast_entry_setting_defines_the_macro_for_exactly_the_texts_that_gate_on_it() {
        let gated = "#ifndef HAWK_FAST_ENTRIES\n#define HAWK_FAST_ENTRIES 0\n#endif";
        assert_eq!(
            fast_entry_defines(true, [gated].into_iter()),
            vec!["HAWK_FAST_ENTRIES=1".to_string()]
        );
        assert!(fast_entry_defines(false, [gated].into_iter()).is_empty());
        assert!(fast_entry_defines(true, ["int k;"].into_iter()).is_empty());
    }

    #[test]
    fn a_request_for_another_target_id_is_refused_naming_both_ids() {
        let request = KernelRequest {
            target: "accel".into(),
            ..plain_request()
        };
        let why = serves_all(&TestHost, &request).unwrap_err();
        assert_eq!(
            why.reason,
            "the library test_host serves the target host, not accel"
        );
        serves_all(&TestHost, &plain_request()).unwrap();
    }

    use crate::lower::unit_meta::SlotRole;
    use aether_contract::refuse::RefusalKind;
    use aether_contract::types::Role;
    use raptor_ir::door::{rx_ctx_free, rx_ctx_new, RX_OK};
    use raptor_ir::dump::rx_load;

    #[test]
    fn the_answer_states_the_working_set_the_python_model_gives_for_the_kernel() {
        use raptor_ir::door::{rx_ctx_free, rx_ctx_new};
        use raptor_ir::dump::rx_load;
        let oracle = codec::json::parse(include_str!(
            "../../../../../raptor/rs/wings/tests/data/working_set_oracle.json"
        ))
        .unwrap();
        let docs = CardSet::new(crate::testing::DOCUMENTS);
        let mut checked = 0;
        for case in oracle.get("cases").unwrap().arr() {
            let name = case.get("name").and_then(codec::json::J::str).unwrap();
            let text = case.get("dump").and_then(codec::json::J::str).unwrap();
            let ctx = rx_ctx_new();
            let (mut handles, mut n) = (vec![0u32; 4096], 0usize);
            // SAFETY: `ctx` is the live context made above; the buffer holds `cap` handles.
            let status = unsafe {
                rx_load(
                    ctx,
                    text.as_ptr().cast(),
                    text.len(),
                    handles.as_mut_ptr(),
                    handles.len(),
                    &mut n,
                )
            };
            assert_eq!(status, 0, "{name}");
            let sinks = case.get("sinks").unwrap().arr();
            let request = KernelRequest {
                body: Body::Plain(Member {
                    name: name.into(),
                    sinks: sinks.iter().map(|p| handles[p.int() as usize]).collect(),
                    declared: vec![],
                    force: None,
                    exempt: vec![],
                }),
                ..plain_request()
            };
            let cards = crate::testing::load_cards(&request, &docs).unwrap();
            let want = case.get("figures").unwrap().arr()[0]
                .get("bytes")
                .unwrap()
                .int();
            assert_eq!(working_set(ctx, &request, &cards).unwrap(), want, "{name}");
            checked += 1;
            // SAFETY: the context is not used again.
            unsafe { rx_ctx_free(ctx) };
        }
        assert_eq!(checked, 15);
    }

    /// A request for the test device whose facts answer is `device_facts`.
    fn device_request(device_facts: String) -> KernelRequest {
        KernelRequest {
            target: "accel".into(),
            facts: device_facts,
            ..plain_request()
        }
    }

    /// The device facts answer for a stated architecture (none: the card's default).
    fn facts_of_arch(arch: Option<&str>) -> String {
        crate::testing::device_facts(arch)
    }

    /// The warp rows a device request's split may take, for the scalar type, the companions and the architecture it states.
    fn warp_rows_of(scalar: Scalar, companions: &[&str], arch: Option<&str>) -> Vec<(i64, String)> {
        let mut request = device_request(facts_of_arch(arch));
        request.scalar = scalar;
        request.companions = companions.iter().map(|id| (*id).to_string()).collect();
        request.writers = companions
            .iter()
            .map(|id| ((*id).to_string(), host_writer()))
            .collect();
        let cards =
            crate::testing::load_cards(&request, &CardSet::new(crate::testing::DOCUMENTS)).unwrap();
        let rows = stages::stage_facts(&request, &cards.deciding)
            .unwrap()
            .team
            .warp_eigh;
        rows.into_iter().map(|row| (row.n, row.scalar)).collect()
    }

    /// Oracle: the old rule of the warp form (the removed hawk test): a float32 build takes the row on any device; a float64 build
    /// only where the double rate is fast: the `fast` words yes, the `slow` words and no stated architecture no; a build with a
    /// host target has no warp.
    #[test]
    fn a_double_build_takes_the_warp_row_only_where_fp64_is_fast_and_a_host_target_takes_none() {
        let row = |scalar: &str| vec![(32, scalar.to_string())];
        for (arch, double) in [
            (Some("slow_a"), false),
            (Some("slow_b"), false),
            (None, false),
            (Some("fast_a"), true),
            (Some("fast_b"), true),
        ] {
            let rows = warp_rows_of(Scalar::Float64, &[], arch);
            assert_eq!(
                rows,
                if double { row("float64") } else { vec![] },
                "{arch:?}"
            );
            let rows = warp_rows_of(Scalar::Float32, &[], arch);
            assert_eq!(rows, row("float32"), "{arch:?}");
        }
        assert_eq!(warp_rows_of(Scalar::Float32, &["host"], Some("fast_a")), []);
        let host = scalar_request(Scalar::Float32, "host");
        let card = card::TargetCards::deciding(&crate::testing::FixtureCards::host()).clone();
        assert_eq!(
            stages::stage_facts(&host, &card).unwrap().team.warp_eigh,
            []
        );
        assert_eq!(warp_rows_of(Scalar::Banded, &[], Some("fast_a")), []);
    }

    #[test]
    fn a_request_with_no_device_target_states_no_wide_class() {
        let cards =
            crate::testing::load_cards(&plain_request(), &CardSet::new(crate::testing::DOCUMENTS))
                .unwrap();
        assert_eq!(cards.target.wide_class(), None);
    }

    /// A host request with no body of its own, the caller's settings all at their defaults.
    fn plain_request() -> KernelRequest {
        let mut request = KernelRequest::from_json(
            r#"{"name": "k", "scalar": "Float64", "target": "host", "kind": {"guard": "Default", "active_set": false, "sink": "Plain"}, "body": {"Plain": {"name": "k", "sinks": [0], "declared": [], "exempt": []}}}"#,
        )
        .unwrap();
        request.facts = crate::testing::host_writer_facts();
        request
    }

    /// A declared slot of the given type.
    fn slot(name: &str, dtype: Dtype) -> DeclaredSlot {
        DeclaredSlot {
            role: Role::Mutable,
            name: name.into(),
            dtype,
            shape: vec![2],
            tag: None,
            axes: vec![],
            zeroed: false,
            counts: None,
            like: None,
            facts: PlaneFacts::default(),
            winner_of: None,
            companion_of: None,
        }
    }

    /// A body with no sinks.
    fn body(name: &str) -> Member {
        Member {
            name: name.into(),
            sinks: vec![],
            declared: vec![],
            force: None,
            exempt: vec![],
        }
    }

    /// The writer record of the test host, as its wing answers it.
    fn host_writer() -> Json {
        crate::testing::writer_record(&TestHost)
    }

    /// The writer record of the test device, as its wing answers it.
    fn device_writer() -> Json {
        crate::testing::writer_record(&crate::testing::TestDevice)
    }

    /// A request for `scalar` for the test target `target` (`host` or `accel`), under a facts answer that states its writer only.
    fn scalar_request(scalar: Scalar, target: &str) -> KernelRequest {
        let facts = match target {
            "host" => crate::testing::host_writer_facts(),
            _ => crate::testing::device_writer_facts(),
        };
        KernelRequest {
            scalar,
            target: target.into(),
            facts,
            ..plain_request()
        }
    }

    /// Oracle: the sentence the old build refused a banded kernel with when a target was not a device; each library refuses by its own
    /// writer, so the host library refuses it in a build with a device library too.
    #[test]
    fn a_banded_kernel_for_the_host_is_refused_with_the_sentence_of_the_old_build() {
        let mut host_beside_a_device = scalar_request(Scalar::Banded, "host");
        host_beside_a_device.companions = vec!["accel".into()];
        host_beside_a_device.writers = vec![("accel".into(), device_writer())];
        for request in [scalar_request(Scalar::Banded, "host"), host_beside_a_device] {
            let why = scope(&request).unwrap_err();
            assert_eq!(
                why.reason,
                "\"k\": banded runs on device execution paths; on the host use float64 (target 'host' is not a device)"
            );
        }
    }

    /// A device library that leads a build with a host library lowers a banded kernel (the host library refuses it by its own
    /// writer), and a request that lists its own target among the companions is refused by name.
    #[test]
    fn a_device_library_beside_a_host_takes_a_banded_kernel_and_a_companion_is_never_its_own_target(
    ) {
        let mut lead = scalar_request(Scalar::Banded, "accel");
        scope(&lead).unwrap();
        lead.companions = vec!["host".into()];
        lead.writers = vec![("host".into(), host_writer())];
        scope(&lead).unwrap();
        lead.scalar = Scalar::Float64;
        lead.companions = vec!["accel".into()];
        let why = scope(&lead).unwrap_err();
        assert!(why.reason.contains("companions"), "{}", why.reason);
    }

    #[test]
    fn a_host_kernel_without_cells_and_a_banded_kernel_for_the_device_are_not_refused() {
        scope(&scalar_request(Scalar::Float64, "host")).unwrap();
        scope(&scalar_request(Scalar::Banded, "accel")).unwrap();
    }

    /// The answer for the host to the kernel with two dispatch groups over one sink (an IR dump recorded from the front end), with a
    /// vector and a matrix input declared beside the slots its body binds.
    fn lowered_two_groups() -> KernelAnswer {
        lowered_two_groups_as(|_| {}).unwrap()
    }

    /// The answer to the two-group kernel's request after `edit` has changed it.
    fn lowered_two_groups_as(
        edit: impl FnOnce(&mut KernelRequest),
    ) -> Result<KernelAnswer, Refusal> {
        const DUMP: &str = include_str!("../../tests/data/two_groups.dump");
        let ctx = rx_ctx_new();
        // SAFETY: `ctx` is the live context just made.
        assert_eq!(
            unsafe { raptor_wings::declare::rw_declare_kinds(ctx) },
            RX_OK
        );
        let mut roots = vec![0u32; 4096];
        let mut loaded = 0;
        // SAFETY: `ctx` is the live context just made, the text and the buffers outlive the call.
        let status = unsafe {
            rx_load(
                ctx,
                DUMP.as_ptr().cast(),
                DUMP.len(),
                roots.as_mut_ptr(),
                roots.len(),
                &mut loaded,
            )
        };
        assert_eq!(status, RX_OK);
        let facts = crate::testing::host_facts();
        let mut request = plain_request();
        request.facts = facts;
        request.body = Body::Plain(Member {
            // the one sink of the dump is its last root, the assignment to `y`
            sinks: vec![roots[10]],
            declared: vec![
                DeclaredSlot {
                    role: Role::PlaneIn,
                    shape: vec![3],
                    ..slot("v", Dtype::F64)
                },
                DeclaredSlot {
                    role: Role::PlaneIn,
                    shape: vec![2, 2],
                    ..slot("m", Dtype::F64)
                },
            ],
            ..body("k")
        });
        edit(&mut request);
        let answer = lower(&TestHost, ctx, &request.to_json(), &request.facts);
        // SAFETY: `ctx` is the live context made above and is not used after.
        unsafe { rx_ctx_free(ctx) };
        answer
    }

    /// Oracle: the old build set the routing of a banded build itself (a banded mode has cells, which route to the ordered stages), so a
    /// banded request that does not say so lowers to the answer of one that does; a request of another scalar is as it states.
    #[test]
    fn a_banded_request_routes_to_ordered_whether_or_not_it_says_so() {
        let banded = |route: bool| {
            let ctx = rx_ctx_new();
            // SAFETY: `ctx` is the live context just made, and is not used after the free below.
            let c = unsafe { &mut *ctx };
            assert_eq!(
                unsafe { raptor_wings::declare::rw_declare_kinds(ctx) },
                RX_OK
            );
            let x = c
                .make(
                    "Leaf",
                    "f64",
                    &[],
                    None,
                    &[],
                    "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))",
                )
                .unwrap();
            let sum = c
                .make(
                    "Op",
                    "f64",
                    &[],
                    None,
                    &[x, x],
                    "(('kind', 'add'), ('literal', None))",
                )
                .unwrap();
            let out = c
                .make(
                    "Assign",
                    "f64",
                    &[],
                    None,
                    &[sum],
                    "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'))",
                )
                .unwrap();
            let mut request = scalar_request(Scalar::Banded, "accel");
            request.facts = facts_of_arch(None);
            request.image_format = Some("Blob".into());
            request.settings.route_to_ordered = route;
            request.body = Body::Plain(Member {
                sinks: vec![out],
                ..body("k")
            });
            let answer = lower(&TestDevice, ctx, &request.to_json(), &request.facts);
            // SAFETY: `ctx` is the live context made above and is not used after.
            unsafe { rx_ctx_free(ctx) };
            answer.unwrap().to_json()
        };
        assert_eq!(banded(false), banded(true));
        let card = card::TargetCards::deciding(&crate::testing::FixtureCards::host()).clone();
        for (scalar, route, routed) in [
            (Scalar::Float64, false, false),
            (Scalar::Float64, true, true),
            (Scalar::Float32, false, false),
            (Scalar::Float32, true, true),
            (Scalar::Banded, false, true),
        ] {
            let mut request = scalar_request(scalar, "accel");
            request.settings.route_to_ordered = route;
            assert_eq!(
                stages::stage_facts(&request, &card).unwrap().routed,
                routed,
                "{scalar:?} {route}"
            );
        }
    }

    /// Oracle: the specification's rule, a kernel that states no index width has 32 bits.
    #[test]
    fn the_stage_facts_state_the_index_width_the_request_states_and_32_bits_when_it_states_none() {
        let card = card::TargetCards::deciding(&crate::testing::FixtureCards::host()).clone();
        let mut request = scalar_request(Scalar::Float64, "host");
        let bits = |request: &KernelRequest| {
            stages::stage_facts(request, &card)
                .unwrap()
                .index_width
                .bits()
        };
        assert_eq!(bits(&request), 32);
        request.index_width = Some(IndexWidth::of_bits(64).unwrap());
        assert_eq!(bits(&request), 64);
        request.index_width = Some(IndexWidth::of_bits(32).unwrap());
        assert_eq!(bits(&request), 32);
    }

    /// Oracle: the kernel's own source, read by hand: `y` is the mutable output, `x`, `v` and `m` are only read. A slot's element count
    /// is the product of its shape, 1 for a scalar.
    #[test]
    fn every_slot_states_whether_the_kernel_writes_it_and_no_element_count() {
        let answer = lowered_two_groups();
        let slots: Vec<_> = answer
            .units
            .iter()
            .flat_map(|u| &u.meta.body.slots)
            .collect();
        let found = |name: &str| {
            *slots
                .iter()
                .find(|s| s.name == name)
                .unwrap_or_else(|| panic!("slot {name}"))
        };
        assert!(!found("x").written && found("y").written);
        for name in ["v", "m"] {
            let slot = found(name);
            assert!(
                slot.shape.iter().product::<i64>() > 1 && !slot.written,
                "{name}"
            );
        }
        let json = answer.to_json();
        assert_eq!(json.matches("\"elements\":").count(), 0);
        assert_eq!(json.matches("\"written\":").count(), slots.len());
    }

    /// Oracle: the table in aether's `runtime_names.rs` (`mirror_of`), read by hand: a mutable slot is a `GRefMirror` when it has a
    /// rank and a `ScalarHandle` when it has none; a vector or matrix input or an output is a `GRefMirror`; a per-sample, lookup or
    /// terminated slot is a `ScalarHandle`; a uniform or the sample count is passed by `value`.
    #[test]
    fn every_slot_of_a_lowered_kernel_states_how_it_crosses_the_launch_boundary() {
        let answer = lowered_two_groups();
        let slots: Vec<_> = answer
            .units
            .iter()
            .flat_map(|u| &u.meta.body.slots)
            .collect();
        let mirror_of = |name: &str| {
            let slot = slots
                .iter()
                .find(|s| s.name == name)
                .unwrap_or_else(|| panic!("slot {name}"));
            (slot.role, slot.shape.len(), slot.mirror.as_str())
        };
        // rank 0: a per-sample read is a scalar handle, a mutable output without rank too
        assert_eq!(mirror_of("x"), (SlotRole::PlaneIn, 0, "ScalarHandle"));
        assert_eq!(mirror_of("y"), (SlotRole::Mutable, 0, "ScalarHandle"));
        // ranked: a vector and a matrix input, one role, are each read through a mirror
        assert_eq!(mirror_of("v"), (SlotRole::PlaneIn, 1, "GRefMirror"));
        assert_eq!(mirror_of("m"), (SlotRole::PlaneIn, 2, "GRefMirror"));
        // the answer's JSON states it on every slot
        let json = answer.to_json();
        let count = slots.len();
        assert_eq!(json.matches("\"mirror\":").count(), count);
        assert_eq!(KernelAnswer::from_json(&json).unwrap(), answer);
    }

    #[test]
    fn a_scalar_mode_has_one_byte_width() {
        assert_eq!(real_bytes(Scalar::Float32), 4);
        assert_eq!(real_bytes(Scalar::Float64), 8);
        assert_eq!(real_bytes(Scalar::Banded), 8);
    }

    #[test]
    fn a_slot_named_twice_is_kept_once_or_refused() {
        let mut held = vec![];
        merge_slot(&mut held, slot("out", Dtype::F64)).unwrap();
        merge_slot(&mut held, slot("out", Dtype::F64)).unwrap();
        assert_eq!(held.len(), 1);
        let why = merge_slot(&mut held, slot("out", Dtype::F32)).unwrap_err();
        assert!(why.contains("slot out is declared twice"), "{why}");
        assert_eq!(held.len(), 1);
    }

    #[test]
    fn a_forced_access_is_refused_where_it_would_be_dropped() {
        assert!(carries_no_forced_access(&body("a"), "a member").is_ok());
        let mut forced = body("a");
        forced.force = Some(Access::SampleLocal);
        let refusal = carries_no_forced_access(&forced, "a member").unwrap_err();
        assert_eq!(refusal.kind, RefusalKind::NotWritten);
        assert!(refusal.reason.contains("a member"), "{}", refusal.reason);
    }

    #[test]
    fn an_exempt_plane_goes_to_the_piece_that_holds_it() {
        let mut first = body("a");
        first.exempt = vec!["p".into(), "q".into()];
        let mut second = body("b");
        second.exempt = vec!["p".into()];
        let bodies = [first, second];
        let names = |list: &[&str]| list.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        // one piece reads p, another declares q and reads nothing else, a third holds neither
        assert_eq!(keep_held(&bodies, &names(&["p"]), &[]), names(&["p"]));
        assert_eq!(
            keep_held(&bodies, &names(&[]), &[slot("q", Dtype::F64)]),
            names(&["q"])
        );
        assert!(keep_held(&bodies, &names(&["r"]), &[]).is_empty());
    }

    #[test]
    fn two_units_of_one_name_are_refused() {
        let units = |names: &[&str]| -> Vec<Pending> {
            names
                .iter()
                .map(|name| Pending::of(&body(name), None))
                .collect()
        };
        assert!(distinct_names(&units(&["k", "k_2", "k_3"])).is_ok());
        let refusal = distinct_names(&units(&["k", "k_2", "k_2"])).unwrap_err();
        assert_eq!(refusal.kind, RefusalKind::Fault);
        assert!(refusal.reason.contains("named k_2"), "{}", refusal.reason);
    }

    /// Oracle: `address_bits_for` of the same count (the type holds a count when the count itself is a value of the type): a plane
    /// of 2^32 - 1 elements fits 32 bits, one more element needs 64.
    #[test]
    fn a_request_states_the_wide_address_exactly_when_a_count_of_it_needs_64_bits() {
        let with_extent = |extent: i64| {
            let mut request = plain_request();
            let mut wide = slot("w", Dtype::F64);
            wide.shape = vec![extent];
            let Body::Plain(member) = &mut request.body else {
                unreachable!("the request is a plain body")
            };
            member.declared.push(wide);
            request
        };
        assert_eq!(address_bytes(&plain_request()).unwrap(), 4);
        assert_eq!(address_bytes(&with_extent(4_294_967_295)).unwrap(), 4);
        assert_eq!(address_bytes(&with_extent(4_294_967_296)).unwrap(), 8);
        let mut axes = with_extent(65_536);
        axes.lane_space = vec![request::LaneAxis {
            label: None,
            extent: Some(65_536),
        }];
        assert_eq!(
            address_bytes(&axes).unwrap(),
            4,
            "axes are not multiplied across planes"
        );
    }

    /// A request for the plain kernel that also declares a plane taking the extents of `x`, with the relations `rows`.
    fn request_with_derived_plane(rows: &[(&str, &str)]) -> KernelRequest {
        let mut request = plain_request();
        let mut gradient = slot("g", Dtype::F64);
        gradient.like = Some("x".into());
        let Body::Plain(member) = &mut request.body else {
            unreachable!("the request is a plain body")
        };
        member.declared.extend([slot("x", Dtype::F64), gradient]);
        request.relations = rows
            .iter()
            .map(|(plane, of)| request::Relation {
                plane: (*plane).into(),
                of: (*of).into(),
                kind: RelationKind::Gradient,
            })
            .collect();
        request
    }

    #[test]
    fn a_relation_of_a_plane_the_kernel_lacks_is_refused_by_name_and_an_of_outside_it_is_kept() {
        let named =
            |rows: &[(&str, &str)]| relations_name_planes(&request_with_derived_plane(rows), &[]);
        assert!(named(&[("g", "x")]).is_ok());
        // `of` names the plane the relation's plane is of, which a derived kernel need not bind
        assert!(named(&[("g", "nowhere")]).is_ok());
        let why = named(&[("ghost", "x")]).unwrap_err();
        assert_eq!(
            why.reason,
            "lower: the relation names plane 'ghost', which is no plane of the kernel"
        );
        let why = named(&[("g", "")]).unwrap_err();
        assert_eq!(
            why.reason,
            "lower: the relation of plane 'g' names no plane it is of"
        );
    }
}
