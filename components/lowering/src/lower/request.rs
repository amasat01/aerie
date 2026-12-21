//! The request of the lowering and its answer: one request per kernel, answered with the units the kernel lowers to. Both are
//! closed-schema JSON on the rules of the writers' contract: every key is stated, a key the reader does not know is refused by
//! name, a required key that is missing is refused by name. Nothing here knows how a caller
//! records its kernels.
use super::derived::DerivedKernel;
use super::request_members::{
    build_read, derivative_read, lanes_read, plane_facts_agree, reads_first_read, refine_read,
    run_stores_read, slots_stated_once,
};
pub use super::request_members::{
    BuildAsk, DerivativeTag, FusedLane, PlaneFacts, PlaneGroup, RefinePlanes,
};
use super::unit_meta::{Contraction, DispatchCosts, PeerRecord, StepsPair, UnitMeta, Wire};
use crate::facts;
use aerie_record::description::Description;
use aether_contract::answer::RowPlane;
use aether_contract::answer::{CompanionFact, Facts, StepFacts};
use aether_contract::json::{Contract, Json};
use aether_contract::refuse::{bad, unknown, Refusal};
use aether_contract::types::{
    Access, Dtype, FoldForm, Guard, MapBits, Role, Scalar, SinkPolicy, ThreadBox,
};
use raptor_wings::blocks::LinalgForm;
use rcore::integers::{self, IndexWidth};
use std::fmt::Debug;

/// A slot the caller declares for a kernel's walk: the role and name the slot is keyed on and its type.
#[derive(Debug, Clone, PartialEq)]
pub struct DeclaredSlot {
    /// What the slot holds.
    pub role: Role,
    /// The slot's name.
    pub name: String,
    /// The element type.
    pub dtype: Dtype,
    /// The extents, empty for a scalar.
    pub shape: Vec<i64>,
    /// The type's tag, when it has one.
    pub tag: Option<String>,
    /// The axes of a plane the slot declares, in storage order (empty for a plane declared without axes).
    pub axes: Vec<LaneAxis>,
    /// Whether the slot is a written plane the runtime zeroes before the run.
    pub zeroed: bool,
    /// The plane this slot counts the appends into, when it is the one-element count of an appended plane.
    pub counts: Option<String>,
    /// The plane this slot ranks, when it is the plane of winner lanes of a minimum or maximum taken in lane order.
    pub winner_of: Option<String>,
    /// The plane this slot holds the correction of, when it is the companion plane of a compensated accumulate or of a sum over
    /// samples.
    pub companion_of: Option<String>,
    /// The plane whose extents this slot takes, when the run makes the slot itself: a scratch plane the kernel writes and
    /// reads in its own launches and no caller binds.
    pub like: Option<String>,
    /// What the slot's plane states for a binder only (sorted, notes, group).
    pub facts: PlaneFacts,
}

/// One kernel body: the nodes it writes and how its walk is taken over them.
#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    /// The member's name.
    pub name: String,
    /// The node handles it writes, in the context that holds the kernel's IR.
    pub sinks: Vec<u32>,
    /// The slots the caller declares beyond those the body binds.
    pub declared: Vec<DeclaredSlot>,
    /// The access class forced on the walk, when one is.
    pub force: Option<Access>,
    /// The planes exempt from the access check.
    pub exempt: Vec<String>,
}

/// What the kernel's body is.
#[derive(Debug, Clone, PartialEq)]
pub enum Body {
    /// One body.
    Plain(Member),
    /// A chain of bodies, cut where the lowering decides.
    Chain(Vec<Member>),
    /// Bodies fused as lanes of one unit.
    Fused(Vec<Member>),
}

/// A set of lanes the caller builds: the launch runs lane `map[t]` for launch lane `t`, or lane `t` itself for a prefix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexSet {
    /// The word size of the map.
    pub bits: MapBits,
    /// Whether the set is the first lanes up to a count, with no map.
    pub prefix: bool,
}

/// The kind of the kernel as its author states it.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestKind {
    /// How a sample is guarded.
    pub guard: Guard,
    /// Whether the guard is an active set the launch runs over.
    pub active_set: bool,
    /// Whether the runtime fills the active set, as it does for the sweep unit of a segmented group (the stale samples) and not the
    /// caller. A set a caller asks for is built from the caller's mask and follows it; the runtime's has no mask to follow. The
    /// lowering sets it on the sweep's request alone: a request cannot state it.
    pub runtime_set: bool,
    /// The index set of lanes the kind declares, when it does.
    pub lanes: Option<IndexSet>,
    /// How the sinks are summed.
    pub sink: SinkPolicy,
}

/// How wide values are held: placed in scratch planes where the target needs them (`Auto`), kept in the thread (`Thread`), or
/// shared by a warp (`Team`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum WideForm {
    /// Chosen by the lowering.
    #[default]
    Auto,
    /// Each thread keeps its wide values.
    Thread,
    /// A warp holds each lane's wide values.
    Team,
}

/// The settings the caller states for the build; a setting left out has the default stated here.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// How a fold is written.
    pub fold_form: FoldForm,
    /// How wide values are held.
    pub wide_form: WideForm,
    /// How the linear algebra of a lane is held: block sums kept for a team of threads, or written per entry.
    pub linalg_form: LinalgForm,
    /// Whether a keyed accumulate is routed to the ordered stages. A banded build routes whatever this says; for the other scalars it
    /// is as stated.
    pub route_to_ordered: bool,
    /// The launch bounds a device kernel states.
    pub launch_bounds: Option<(i64, i64)>,
    /// The fold's step count, when stated.
    pub fold_rows: Option<i64>,
    /// The warps of a team, and of a build.
    pub warps: i64,
    /// The threads a team is forced to; zero leaves it to the lowering.
    pub team_threads: i64,
    /// Five layout sizes in place of the derived ones.
    pub exports: Option<[u64; 5]>,
    /// Whether the device text is followed by its table of literals.
    pub literal_table: bool,
    /// Whether the units of the segmented form of an automatic dispatch group are built beside the fused unit, and the fused unit's
    /// record names them. Asked for a kernel whose one automatic group has a selector no sink of the kernel writes, in a plain body,
    /// it adds one unit per branch and the classify unit; any other kernel (no automatic group, a dynamic selector, a chain or fused
    /// body, several groups) is built as if it were not asked, and that is not an error.
    pub auto_segmented_set: bool,
    /// Whether a device unit builds its fast entry points: the unit text gates them behind a macro, which the device compile defines
    /// when this is set.
    pub fast_entries: bool,
}

/// One axis the caller declares: its label and extent, each when it has one (a runtime axis has no extent).
#[derive(Debug, Clone, PartialEq)]
pub struct LaneAxis {
    /// The axis's label.
    pub label: Option<String>,
    /// The axis's extent, at least 1.
    pub extent: Option<i64>,
}

/// How many steps one launch of a finishing kernel takes, as the caller declares it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Steps {
    /// A fixed count, at least 1.
    Fixed(i64),
    /// The runner chooses, up to `max` (at least 1).
    Auto {
        /// The most steps of one launch.
        max: i64,
    },
}

/// How a derived plane relates to the plane it is derived from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RelationKind {
    /// The accumulated gradient of the plane.
    Gradient,
    /// The tangent of the plane.
    Tangent,
    /// The cotangent arriving at the plane.
    Cotangent,
    /// The plane's value at the next step.
    Next,
    /// A plane shaped like the plane it is derived from and read as its adjoint.
    AdjointLike,
}

/// Every kind of relation, with the word a request states it by.
pub const RELATION_KINDS: [(RelationKind, &str); 5] = [
    (RelationKind::Gradient, "gradient"),
    (RelationKind::Tangent, "tangent"),
    (RelationKind::Cotangent, "cotangent"),
    (RelationKind::Next, "next"),
    (RelationKind::AdjointLike, "adjoint_like"),
];

impl RelationKind {
    /// The word a request states the kind by.
    #[must_use]
    pub fn word(self) -> &'static str {
        RELATION_KINDS
            .iter()
            .find(|(kind, _)| *kind == self)
            .map_or("", |(_, word)| word)
    }
}

/// One derived plane and the plane it is derived from: the request states every such pair, and the lowering decides nothing from
/// a plane's name.
#[derive(Debug, Clone, PartialEq)]
pub struct Relation {
    /// The derived plane.
    pub plane: String,
    /// The plane it is derived from.
    pub of: String,
    /// How it is derived.
    pub kind: RelationKind,
}

/// One request: a kernel and what the lowering needs to know about it beyond the IR.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelRequest {
    /// The kernel's name.
    pub name: String,
    /// The scalar type.
    pub scalar: Scalar,
    /// The id of the target the request is for: the one the library serves (`Backend::target_id`).
    pub target: String,
    /// The kernel's kind.
    pub kind: RequestKind,
    /// The kernel's body.
    pub body: Body,
    /// The single step of a kernel written as two paths.
    pub one_step: Option<Member>,
    /// The kernels derived from this one (a taping twin, a reverse unit), answered in the same table after its own units.
    pub derived: Vec<DerivedKernel>,
    /// The samples one lane group covers when the launch runs over an active set.
    pub group: i64,
    /// The planes the caller declares for the kernel (an output it declares is its own, not the runtime's).
    pub planes: Vec<String>,
    /// The build's settings.
    pub settings: Settings,
    /// The format the caller compiles a device text to; a request with a device target states it.
    pub image_format: Option<String>,
    /// The steps of one launch, when the kernel finishes samples and the caller declares them.
    pub steps: Option<Steps>,
    /// The kernel's lane axes.
    pub lane_space: Vec<LaneAxis>,
    /// The parameter planes the caller declares shared: one value for every lane.
    pub shared: Vec<String>,
    /// The kernel's broadcast pattern: for a matrix plane or a table the kernel reads at lane indices, whether it varies along each lane
    /// axis.
    pub broadcast: Vec<(String, Vec<bool>)>,
    /// The payload of each broadcast table: the extents of the table's own leading dimensions (none for a table of scalars), stated by
    /// the caller for the planes that are tables. A table with a pattern and no payload here is read as it always was.
    pub table_payloads: Vec<(String, Vec<i64>)>,
    /// The facts answer of the library for the request's target: no member of the request text, the door derives it from `machine`
    /// (a replay tool states the one it recorded) and hands it to the lowering beside the text.
    pub facts: String,
    /// The machine answer of the library's own target (`{key, stated, tools_absent}`), as its machine entry answered it, handed on
    /// unread into the build asks; a request lowered from recorded facts alone states none, and its answer then makes no build.
    pub machine: Option<Json>,
    /// Whether the first kernel's host texts carry the self-check exports block. A set of kernels built into one host library asks
    /// every kernel with false and takes the block once from the set text; a text that is compiled alone asks with true. A device
    /// text always keeps its block (each device unit's image is a module of its own, and its layout self-check reads the block).
    /// No other part of any text changes.
    pub exports_block: bool,
    /// The ids of the targets of the build that other libraries serve, which follow this library's cut (a library never lists its
    /// own target).
    pub companions: Vec<String>,
    /// The record the leading library of the build answered with, under the id of the target it serves, handed in unread: the cut
    /// and the numbers this library lowers to.
    pub peer: Option<(String, PeerRecord)>,
    /// The writer record of each other library of the build (each companion and the leader), under the id of the target it serves:
    /// the text that library's writer entry answers (the `writer` member of its facts answer), handed in unread as a JSON string.
    pub writers: Vec<(String, Json)>,
    /// Kernel names the runtime reserves for its own units; a kernel or a derived kernel named after one is refused.
    pub reserved_names: Vec<String>,
    /// Every derived plane of the kernel and the plane it is derived from.
    pub relations: Vec<Relation>,
    /// What the kernel is to its primal, when it is a derivative.
    pub derivative: Option<DerivativeTag>,
    /// The planes the kernel reads before it writes them, sorted.
    pub reads_first: Vec<String>,
    /// The index width the kernel states, when the front end states one: the width of its sample index, of the address type its
    /// units are compiled with and of the planes that hold a sample number. A derived kernel takes its primal's. Every record the
    /// backend writes reads the width through [`KernelRequest::kernel_index_width`].
    pub index_width: Option<IndexWidth>,
    /// The planes the kernel stores once for the whole run (a parameter's gradient): no sample owns them; sorted.
    pub run_stores: Vec<String>,
    /// The planes of the refine entry, when the kernel declares a time step.
    pub refine: Option<RefinePlanes>,
    /// The lanes of a fused entry.
    pub lanes: Vec<FusedLane>,
    /// What the build asks copy from the request.
    pub build: BuildAsk,
}

/// The text a unit has for one target, with the facts the caller reads back.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetText {
    /// The id of the target, as the library that serves it states it; the key of the unit's record for the target.
    pub key: String,
    /// The whole translation-unit text.
    pub text: String,
    /// The body inside the text.
    pub body: String,
    /// The entry function's name.
    pub entry: String,
    /// The scalar mode's id.
    pub mode: String,
    /// Whether the lane loop runs its lanes side by side.
    pub vectorised: bool,
    /// The thread box, when the unit has one with an axis.
    pub thread_box: Option<ThreadBox>,
    /// What the writer decided about the unit that its meta states.
    pub facts: Facts,
}

/// The peer member of a request: one record under the id of the target the leading library serves.
fn peer_read(json: &Json) -> Result<(String, PeerRecord), Refusal> {
    let Json::Obj(members) = json else {
        return Err(wrong("peer", "not an object"));
    };
    let [(leader, record)] = members.as_slice() else {
        return Err(wrong("peer", "names not exactly one library"));
    };
    Ok((leader.clone(), PeerRecord::get(Some(record), "peer")?))
}

/// The writer record a member of `writers` carries as text; anything else is kept as given and refused as no record by the caller.
fn record_of(text: &Json) -> Json {
    match text {
        Json::Str(record) => {
            Contract::parse(record).map_or_else(|_| text.clone(), |parsed| parsed.0)
        }
        other => Json::Arr(vec![other.clone()]),
    }
}

/// The stated property `name` of the writer record `record` of the library that serves `id`.
fn property(record: &Json, id: &str, name: &str) -> Result<bool, Refusal> {
    match record.get(name) {
        Some(Json::Bool(value)) => Ok(*value),
        _ => Err(bad(format!("the writer record of {id} states no {name}"))),
    }
}

/// The writers member of a request: one writer record for each companion and for the leader, under its target id, as the text
/// that library's writer entry answers (a JSON object, carried as a string), and none for any other id.
fn writers_read(
    json: Option<&Json>,
    request: &KernelRequest,
) -> Result<Vec<(String, Json)>, Refusal> {
    let records = match json {
        None => vec![],
        Some(Json::Obj(members)) => members
            .iter()
            .map(|(id, text)| (id.clone(), record_of(text)))
            .collect(),
        Some(_) => return Err(wrong("writers", "not an object")),
    };
    let leader = request.peer.iter().map(|(id, _)| id);
    for id in request.companions.iter().chain(leader) {
        let role = if request.companions.contains(id) {
            "companion"
        } else {
            "leader"
        };
        match records.iter().find(|(named, _)| named == id) {
            None => {
                return Err(bad(format!(
                    "request key writers: the {role} {id} states no writer record"
                )))
            }
            Some((_, Json::Obj(_))) => {}
            Some(_) => {
                return Err(bad(format!(
                    "request key writers: the record of {id} is not a writer record (an object)"
                )))
            }
        }
    }
    let named = |id: &String| {
        request.companions.contains(id) || request.peer.as_ref().is_some_and(|(l, _)| l == id)
    };
    if let Some((stray, _)) = records.iter().find(|(id, _)| !named(id)) {
        return Err(bad(format!(
            "request key writers: {stray} is no companion or leader of the request"
        )));
    }
    Ok(records)
}

/// The index width of a kernel that states none: such a kernel runs at most 2^31 - 1 samples.
const UNSTATED_INDEX_BITS: i64 = 32;

impl KernelRequest {
    /// The kernel's index width: the one it states, else 32 bits. The one place the width of a request is decided; its stage
    /// facts, its walk declarations and the dtype of its planes that hold a sample number take it from here.
    ///
    /// # Errors
    /// A refusal when the integer table has no index row of 32 bits, which a kernel that states no width takes.
    pub fn kernel_index_width(&self) -> Result<IndexWidth, Refusal> {
        match self.index_width {
            Some(width) => Ok(width),
            None => IndexWidth::of_bits(UNSTATED_INDEX_BITS).map_err(bad),
        }
    }

    /// The plane `plane` is the `kind` of, when the request states a relation of that kind for it.
    #[must_use]
    pub fn derived_from(&self, plane: &str, kind: RelationKind) -> Option<&str> {
        self.relations
            .iter()
            .find(|r| r.plane == plane && r.kind == kind)
            .map(|r| r.of.as_str())
    }

    /// What the writers of the build's libraries state, as the decisions over the whole build read them (writer-door 3.6): this
    /// library's from its facts answer, every other library's from its record in `writers`.
    ///
    /// # Errors
    /// Refuses a facts answer that states no writer, and a writer record without one of the properties read.
    pub fn build_writers(&self) -> Result<BuildWriters, Refusal> {
        let own = Contract::parse(self.own_facts()?)?.0;
        let own = own
            .get("writer")
            .ok_or_else(|| bad("the facts answer states no writer"))?;
        let others = || {
            self.writers
                .iter()
                .map(|(id, record)| (id.as_str(), record))
        };
        let all = |name: &str| -> Result<bool, Refusal> {
            let mut every = property(own, self.target.as_str(), name)?;
            for (id, record) in others() {
                every &= property(record, id, name)?;
            }
            Ok(every)
        };
        let mut any_sample_per_thread = property(own, &self.target, "sample_per_thread")?;
        for (id, record) in others() {
            any_sample_per_thread |= property(record, id, "sample_per_thread")?;
        }
        Ok(BuildWriters {
            own_unit_image: property(own, &self.target, "unit_image")?,
            own_warp_form: property(own, &self.target, "writes_warp_form")?,
            any_sample_per_thread,
            own_banded: property(own, &self.target, "writes_banded")?,
            all_warp_form: all("writes_warp_form")?,
        })
    }

    /// The facts answer of the library for the request's target.
    ///
    /// # Errors
    /// Refuses a request lowered without one.
    pub fn own_facts(&self) -> Result<&str, Refusal> {
        match self.facts.as_str() {
            "" => Err(bad(format!(
                "no facts answer for the target {}",
                self.target
            ))),
            answer => Ok(answer),
        }
    }
}

/// What the writers of a build state, as the decisions over the whole build read them.
#[allow(
    clippy::struct_excessive_bools,
    reason = "five independent stated properties"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildWriters {
    /// Each unit of this library's writer is a loadable module of its own and keeps its exports block.
    pub own_unit_image: bool,
    /// This library's writer writes the warp form.
    pub own_warp_form: bool,
    /// Some writer of the build writes one sample per thread.
    pub any_sample_per_thread: bool,
    /// This library's writer writes the banded mode.
    pub own_banded: bool,
    /// Every writer of the build writes the warp form: the one decision over the build that remains, the warp rows of the stage split
    /// (a split changes the stages every library of the build lists, which no library's text can follow alone).
    pub all_warp_form: bool,
}

/// The facts of a text as a value.
fn written_facts(facts: &Facts) -> Json {
    let rows = facts
        .row_planes
        .iter()
        .map(|r| {
            Json::Obj(vec![
                ("cell".into(), Json::Str(r.cell.clone())),
                ("slot".into(), Json::Num(r.slot.to_string())),
            ])
        })
        .collect();
    let companions = facts
        .companions
        .iter()
        .map(|c| {
            Json::Obj(vec![
                ("plane".into(), Json::Str(c.plane.clone())),
                ("target".into(), Json::Str(c.target.clone())),
                ("fold_entry".into(), Json::Str(c.fold_entry.clone())),
            ])
        })
        .collect();
    let mixes = facts
        .mix_planes
        .iter()
        .map(|(group, plane)| {
            Json::Obj(vec![
                ("group".into(), Json::Str(group.clone())),
                ("plane".into(), Json::Str(plane.clone())),
            ])
        })
        .collect();
    let mut o = vec![
        ("row_planes".into(), Json::Arr(rows)),
        ("companions".into(), Json::Arr(companions)),
        ("mix_planes".into(), Json::Arr(mixes)),
    ];
    for (key, name) in [
        ("persist_function", &facts.persist_function),
        ("persist_gate", &facts.persist_gate),
        ("range_function", &facts.range_function),
        ("range_gate", &facts.range_gate),
    ] {
        if let Some(name) = name {
            o.push((key.into(), Json::Str(name.clone())));
        }
    }
    if let Some(slot) = facts.fault_slot {
        o.push(("fault_slot".into(), Json::Num(slot.to_string())));
    }
    if let Some(step) = &facts.step {
        o.push((
            "step".into(),
            Json::Obj(vec![
                ("ops".into(), Json::Num(step.ops.to_string())),
                ("entry_counts".into(), Json::Bool(step.entry_counts)),
            ]),
        ))
    }
    Json::Obj(o)
}

/// The facts of a text a value describes.
fn read_written_facts(json: &Json, symbol: String) -> Result<Facts, Refusal> {
    let mut k = Keys::of(json, "facts")?;
    let row_planes = list_of(k.req("row_planes")?, "row_planes", |j| {
        let mut r = Keys::of(j, "row plane")?;
        let found = RowPlane {
            cell: text_of(r.req("cell")?, "cell")?,
            slot: usize::try_from(int_of(r.req("slot")?, "slot")?)
                .map_err(|_| wrong("slot", "not a position"))?,
        };
        r.done()?;
        Ok(found)
    })?;
    let companions = list_of(k.req("companions")?, "companions", |j| {
        let mut c = Keys::of(j, "companion")?;
        let found = CompanionFact {
            plane: text_of(c.req("plane")?, "plane")?,
            target: text_of(c.req("target")?, "target")?,
            fold_entry: text_of(c.req("fold_entry")?, "fold_entry")?,
        };
        c.done()?;
        Ok(found)
    })?;
    let mix_planes = list_of(k.req("mix_planes")?, "mix_planes", |j| {
        let mut m = Keys::of(j, "mix plane")?;
        let found = (
            text_of(m.req("group")?, "group")?,
            text_of(m.req("plane")?, "plane")?,
        );
        m.done()?;
        Ok(found)
    })?;
    let step = k
        .opt("step")
        .map(|j| {
            let mut s = Keys::of(j, "step")?;
            let found = StepFacts {
                ops: int_of(s.req("ops")?, "ops")?,
                entry_counts: flag_of(s.req("entry_counts")?, "entry_counts")?,
            };
            s.done()?;
            Ok(found)
        })
        .transpose()?;
    let persist_function = k
        .opt("persist_function")
        .map(|j| text_of(j, "persist_function"))
        .transpose()?;
    let range_function = k
        .opt("range_function")
        .map(|j| text_of(j, "range_function"))
        .transpose()?;
    let persist_gate = k
        .opt("persist_gate")
        .map(|j| text_of(j, "persist_gate"))
        .transpose()?;
    let range_gate = k
        .opt("range_gate")
        .map(|j| text_of(j, "range_gate"))
        .transpose()?;
    let fault_slot = k
        .opt("fault_slot")
        .map(|j| int_of(j, "fault_slot"))
        .transpose()?;
    k.done()?;
    Ok(Facts {
        symbol,
        row_planes,
        companions,
        step,
        mix_planes,
        persist_function,
        range_function,
        persist_gate,
        range_gate,
        fault_slot,
    })
}

/// The launch a form only one target writes fixes: the threads of a block and the team of the block, stated in the record of the
/// target whose library wrote the form and never in the cut the targets share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnForm {
    /// The threads of one block.
    pub block: i64,
    /// The lanes one block serves.
    pub lanes: i64,
    /// The warps of one block when it serves a single lane.
    pub warps: i64,
}

/// One unit of the answer: its text per target and its typed meta (which names it and holds its digest).
#[derive(Debug, Clone, PartialEq)]
pub struct UnitAnswer {
    /// The unit's text per target.
    pub texts: Vec<TargetText>,
    /// The unit's meta.
    pub meta: UnitMeta,
    /// What the library states of the form only its target writes, for the record of its target: read by the description as it is
    /// filled and none in an answer.
    pub own_form: Option<OwnForm>,
    /// The defines the unit's compile for a target needs, as `(target, define)` pairs: a text that gates code behind a macro the
    /// request's settings turn on. The caller hands them to that target's build.
    pub defines: Vec<(String, String)>,
    /// The dense contraction the unit is, with the route the card chose; none for a unit that is not one.
    pub contraction: Option<Contraction>,
    /// What a binder reads of the unit before a build, as the JSON text of its description; filled when the lowering answers, and
    /// the merge states which backend loads it.
    pub description: Option<String>,
}

/// The answer: the units the kernel lowers to, in order, and the C source of the meta of all the units (the
/// constant data the front end compiles next to the kernel texts).
#[derive(Debug, Clone, PartialEq)]
pub struct KernelAnswer {
    /// The units.
    pub units: Vec<UnitAnswer>,
    /// The C source of the meta.
    pub meta_source: String,
    /// Bytes of per-lane storage the kernel's body declares for its library results (a chain or a fused body: all its members
    /// together), under the fold threshold and form the lowering decided its rolled sites with.
    pub working_set_bytes: i64,
    /// The name of the device card's wide class whose thresholds placed the kernel's wide values: the class nearest the
    /// architecture the request's device facts state. None for a request with no device target.
    pub wide_class: Option<String>,
    /// The measured rows of the `steps_reverse` choice of the target this library serves; the other target's key is empty.
    pub steps_reverse: StepsPair,
    /// The costs a dispatch of the served device target is priced with, read by the runtime; none for a host.
    pub dispatch_costs: Option<DispatchCosts>,
    /// What a library that lowers the same build beside this one must match.
    pub peer: Option<PeerRecord>,
    /// What the build asks copy from the request, handed on to the merge.
    pub build: BuildAsk,
    /// The machine answer the library lowered under, handed on to the merge; none in a merged answer.
    pub machine: Option<String>,
    /// The builds of the merged answer, in link order: per unit with texts, per step, the order of the plan. Empty in the answer of
    /// one library.
    pub builds: Vec<BuildCall>,
}

/// One build of the merged answer: the backend that builds, the unit and the ask it is handed, unread by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct BuildCall {
    /// The machine name of the backend that builds.
    pub aerie: String,
    /// The same backend as a user reads it.
    pub backend: String,
    /// The unit's name.
    pub unit: String,
    /// The input of the backend's build entry.
    pub ask: Json,
}

/// The input of the set text: the unit records of one or several answers, and the five layout sizes the exports block states.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitSet {
    /// The `meta` objects of the units, as the answers carry them, in the order the library lists them.
    pub units: Vec<UnitMeta>,
    /// How many of the units each answer holds, in order; a derived record states its primal's index within its own answer, and
    /// the library's table starts that answer at the sum of the counts before it.
    pub answers: Vec<usize>,
    /// Five layout sizes in place of the ones derived from the headers the text is compiled with.
    pub exports: Option<[u64; 5]>,
}

impl UnitSet {
    /// The input a JSON text describes: `{"units": [<meta>, ...], "answers": [<count>, ...],
    /// "exports": [5 sizes]}`, with `answers` (the counts sum to the units; absent: one answer) and `exports` optional.
    pub fn from_json(source: &str) -> Result<UnitSet, Refusal> {
        let parsed = Contract::parse(source)?;
        let mut keys = Keys::of(&parsed.0, "unit set")?;
        let units = list_of(keys.req("units")?, "units", |j| {
            UnitMeta::get(Some(j), "units")
        })?;
        let answers = match keys.opt("answers") {
            Some(counts) => list_of(counts, "answers", |n| {
                usize::try_from(int_of(n, "answers")?).map_err(|_| wrong("answers", "not a count"))
            })?,
            None => vec![units.len()],
        };
        let counted = answers
            .iter()
            .try_fold(0usize, |sum, n| sum.checked_add(*n));
        if counted != Some(units.len()) {
            return Err(wrong(
                "answers",
                "the counts do not sum to the number of units",
            ));
        }
        let exports = keys.opt("exports").map(layout_sizes).transpose()?;
        keys.done()?;
        Ok(UnitSet {
            units,
            answers,
            exports,
        })
    }
}

/// The members of a closed set, read by their names.
fn pick<T: Debug + Copy>(all: &[T], name: &str, what: &str) -> Result<T, Refusal> {
    all.iter()
        .find(|member| format!("{member:?}") == name)
        .copied()
        .ok_or_else(|| unknown(format!("member {name} of {what}")))
}

/// The members of each closed set a request names, in declaration order.
pub const SCALARS: [Scalar; 3] = [Scalar::Float64, Scalar::Float32, Scalar::Banded];
/// The element type the IR names `name`: a real, `bool`, or a row of the integer table (`integers::of`); `None` for any other name.
#[must_use]
pub fn dtype_named(name: &str) -> Option<Dtype> {
    match name {
        "f64" => Some(Dtype::F64),
        "f32" => Some(Dtype::F32),
        "bool" => Some(Dtype::Bool),
        _ => integers::of(name).map(|row| Dtype::integer(row.dtype)),
    }
}

/// The request's spelling of an element type: the IR's name with its first letter in capitals (`F64`, `I32`, `Uint64`), as the
/// other closed sets are spelled.
fn dtype_word(dtype: &Dtype) -> Json {
    let name = dtype.name();
    let mut letters = name.chars();
    Json::Str(letters.next().map_or_else(String::new, |first| {
        first.to_ascii_uppercase().to_string() + letters.as_str()
    }))
}

/// Reads an element type by its request spelling; a word that names no element type is refused naming it.
fn dtype_of(json: &Json, key: &str) -> Result<Dtype, Refusal> {
    let word = json.str().ok_or_else(|| wrong(key, "not a name"))?;
    let mut letters = word.chars();
    letters
        .next()
        .filter(char::is_ascii_uppercase)
        .and_then(|first| dtype_named(&(first.to_ascii_lowercase().to_string() + letters.as_str())))
        .ok_or_else(|| unknown(format!("member {word} of {key}")))
}
/// The slot roles.
pub const ROLES: [Role; 9] = [
    Role::Mutable,
    Role::PlaneIn,
    Role::Lookup,
    Role::PlaneOut,
    Role::Uniform,
    Role::Terminated,
    Role::WideIn,
    Role::Nsamples,
    Role::Out,
];
/// The access classes.
pub const ACCESSES: [Access; 3] = [
    Access::SampleLocal,
    Access::CrossSampleRead,
    Access::CrossSampleWrite,
];
/// The fold forms.
pub const FOLD_FORMS: [FoldForm; 3] = [FoldForm::Auto, FoldForm::Static, FoldForm::Rolled];
/// The linear algebra forms.
pub const LINALG_FORMS: [LinalgForm; 3] = [LinalgForm::Auto, LinalgForm::Team, LinalgForm::Thread];
/// The wide forms.
pub const WIDE_FORMS: [WideForm; 3] = [WideForm::Auto, WideForm::Thread, WideForm::Team];

/// The keys of one object, handed out by name; `done` refuses a key nobody asked for.
pub struct Keys<'a> {
    /// The members, in the order written.
    items: &'a [(String, Json)],
    /// The keys asked for so far.
    asked: Vec<&'static str>,
    /// What the object stands for, for the refusal text.
    scope: &'static str,
}

impl<'a> Keys<'a> {
    /// Starts reading an object; a value that is not an object is refused by name.
    pub fn of(json: &'a Json, scope: &'static str) -> Result<Keys<'a>, Refusal> {
        match json {
            Json::Obj(items) => Ok(Keys {
                items,
                asked: vec![],
                scope,
            }),
            _ => Err(unknown(format!("request key {scope}: not an object"))),
        }
    }
    /// The value under an optional key; null counts as absent.
    pub fn opt(&mut self, key: &'static str) -> Option<&'a Json> {
        self.asked.push(key);
        let found = self.items.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        found.filter(|value| **value != Json::Null)
    }
    /// The value under a required key.
    pub fn req(&mut self, key: &'static str) -> Result<&'a Json, Refusal> {
        let scope = self.scope;
        self.opt(key)
            .ok_or_else(|| unknown(format!("request key {key} missing in {scope}")))
    }
    /// Refuses a key that was not asked for.
    pub fn done(self) -> Result<(), Refusal> {
        match self
            .items
            .iter()
            .find(|(k, _)| !self.asked.contains(&k.as_str()))
        {
            Some((k, _)) => Err(unknown(format!("request key {k}"))),
            None => Ok(()),
        }
    }
}

/// A value of the wrong shape, refused naming the key.
pub(super) fn wrong(key: &str, what: &str) -> Refusal {
    unknown(format!("request key {key}: {what}"))
}
/// The text of a value.
pub(super) fn text_of(json: &Json, key: &str) -> Result<String, Refusal> {
    json.str()
        .map(String::from)
        .ok_or_else(|| wrong(key, "not text"))
}
/// The integer of a value.
pub(super) fn int_of(json: &Json, key: &str) -> Result<i64, Refusal> {
    json.int().ok_or_else(|| wrong(key, "not an integer"))
}
/// The five layout sizes of a value.
pub(super) fn layout_sizes(j: &Json) -> Result<[u64; 5], Refusal> {
    let values: Vec<u64> = list_of(j, "exports", |n| {
        u64::try_from(int_of(n, "exports")?).map_err(|_| wrong("exports", "not a size"))
    })?;
    values
        .try_into()
        .map_err(|_| wrong("exports", "not five sizes"))
}
/// The flag of a value.
pub(super) fn flag_of(json: &Json, key: &str) -> Result<bool, Refusal> {
    match json {
        Json::Bool(flag) => Ok(*flag),
        _ => Err(wrong(key, "not a flag")),
    }
}
/// The member of a closed set under a key.
pub(super) fn member_of<T: Debug + Copy>(all: &[T], json: &Json, key: &str) -> Result<T, Refusal> {
    pick(
        all,
        json.str().ok_or_else(|| wrong(key, "not a name"))?,
        key,
    )
}
/// The names the runtime reserves for its own units: the ones the machine answer states (`stated.reserved_names`), which the
/// request need not repeat; a request that states them anyway must state the same names, and one that disagrees is refused naming
/// the first name it differs by. A request with no machine answer, or a machine that states none, keeps the request's own.
fn reserved_names(
    machine: Option<&Json>,
    stated: Option<Vec<String>>,
) -> Result<Vec<String>, Refusal> {
    let Some(answer) = machine else {
        return Ok(stated.unwrap_or_default());
    };
    let Some(list) = answer.get("stated").and_then(|s| s.get("reserved_names")) else {
        return Ok(stated.unwrap_or_default());
    };
    let reserved = list_of(list, "machine reserved_names", |n| {
        text_of(n, "reserved_names")
    })?;
    let Some(stated) = stated else {
        return Ok(reserved);
    };
    let differs = stated
        .iter()
        .find(|name| !reserved.contains(name))
        .or_else(|| reserved.iter().find(|name| !stated.contains(name)));
    match differs {
        Some(name) => Err(bad(format!(
            "request key reserved_names: {name:?} is not as the machine answer states the reserved names; leave the member out"
        ))),
        None => Ok(stated),
    }
}

/// The relations of a request: each names a derived plane, the plane it is derived from and the kind, and a plane is derived once.
fn relations_read(json: &Json) -> Result<Vec<Relation>, Refusal> {
    let rows = list_of(json, "relations", |row| {
        let mut keys = Keys::of(row, "relations")?;
        let plane = text_of(keys.req("plane")?, "plane")?;
        let of = text_of(keys.req("of")?, "of")?;
        let word = text_of(keys.req("kind")?, "kind")?;
        keys.done()?;
        let kind = RELATION_KINDS
            .iter()
            .find(|(_, known)| *known == word)
            .map(|(kind, _)| *kind)
            .ok_or_else(|| unknown(format!("member {word} of relations kind")))?;
        if plane == of {
            return Err(wrong(
                "relations",
                &format!("the plane {plane:?} is derived from itself"),
            ));
        }
        Ok(Relation { plane, of, kind })
    })?;
    for (at, row) in rows.iter().enumerate() {
        if rows[..at].iter().any(|other| other.plane == row.plane) {
            return Err(wrong(
                "relations",
                &format!("the plane {:?} is derived twice", row.plane),
            ));
        }
    }
    Ok(rows)
}

/// The machine answer of a request: an object, the one the library's machine entry answered.
fn machine_read(json: &Json) -> Result<Json, Refusal> {
    match json {
        Json::Obj(_) => Ok(json.clone()),
        _ => Err(wrong("machine", "not the object of a machine answer")),
    }
}

/// Refuses a list that names one target twice: a build lowers each target once, and a second entry would be lowered, merged and
/// built as a second copy.
fn distinct(key: &str, targets: Vec<String>) -> Result<Vec<String>, Refusal> {
    match targets
        .iter()
        .enumerate()
        .find(|&(at, target)| targets[..at].contains(target))
    {
        Some((_, twice)) => Err(bad(format!(
            "request key {key}: the target {twice} is named twice"
        ))),
        None => Ok(targets),
    }
}

/// The name of a kernel, which states its units: an empty one names none.
fn kernel_name(json: &Json) -> Result<String, Refusal> {
    match text_of(json, "name")? {
        name if name.is_empty() => Err(bad("request key name: a kernel without a name")),
        name => Ok(name),
    }
}

/// A list of values, each read by `one`.
pub(super) fn list_of<T>(
    json: &Json,
    key: &str,
    one: impl Fn(&Json) -> Result<T, Refusal>,
) -> Result<Vec<T>, Refusal> {
    match json {
        Json::Arr(items) => items.iter().map(one).collect(),
        _ => Err(wrong(key, "not a list")),
    }
}

/// A one-member object `{"Name": payload}`.
fn tagged<'a>(json: &'a Json, key: &str) -> Result<(&'a str, &'a Json), Refusal> {
    match json {
        Json::Obj(items) if items.len() == 1 => Ok((items[0].0.as_str(), &items[0].1)),
        _ => Err(wrong(key, "not a named member")),
    }
}

impl DeclaredSlot {
    /// A scalar lookup plane of the given name and element type.
    pub fn lookup(name: &str, dtype: Dtype) -> DeclaredSlot {
        DeclaredSlot {
            role: Role::Lookup,
            name: name.to_string(),
            dtype,
            shape: vec![],
            tag: None,
            axes: vec![],
            zeroed: false,
            counts: None,
            like: None,
            winner_of: None,
            companion_of: None,
            facts: PlaneFacts::default(),
        }
    }

    /// Reads a declared slot.
    fn read(json: &Json) -> Result<DeclaredSlot, Refusal> {
        let mut keys = Keys::of(json, "slot")?;
        let slot = DeclaredSlot {
            role: member_of(&ROLES, keys.req("role")?, "role")?,
            name: text_of(keys.req("name")?, "name")?,
            dtype: dtype_of(keys.req("dtype")?, "dtype")?,
            shape: list_of(keys.req("shape")?, "shape", |n| int_of(n, "shape"))?,
            tag: keys.opt("tag").map(|t| text_of(t, "tag")).transpose()?,
            axes: keys
                .opt("axes")
                .map(|a| list_of(a, "axes", LaneAxis::read))
                .transpose()?
                .unwrap_or_default(),
            zeroed: keys
                .opt("zeroed")
                .map(|z| flag_of(z, "zeroed"))
                .transpose()?
                .unwrap_or(false),
            counts: keys
                .opt("counts")
                .map(|c| text_of(c, "counts"))
                .transpose()?,
            winner_of: keys
                .opt("winner_of")
                .map(|c| text_of(c, "winner_of"))
                .transpose()?,
            companion_of: keys
                .opt("companion_of")
                .map(|c| text_of(c, "companion_of"))
                .transpose()?,
            like: keys.opt("like").map(|c| text_of(c, "like")).transpose()?,
            facts: PlaneFacts::default(),
        };
        let name = slot.name.clone();
        let facts = PlaneFacts::read(
            &name,
            keys.opt("sorted"),
            keys.opt("notes"),
            keys.opt("group"),
        )?;
        if facts.sorted && slot.tag.as_deref() != Some("index") {
            return Err(bad(format!(
                "slot {name:?} sorted: only an index input (tag \"index\") is declared sorted"
            )));
        }
        let slot = DeclaredSlot { facts, ..slot };
        keys.done()?;
        if let Some(unlabelled) = slot.axes.iter().position(|a| a.label.is_none()) {
            return Err(bad(format!(
                "slot {:?}: axis {unlabelled} has no label; a plane axis is named",
                slot.name
            )));
        }
        Ok(slot)
    }
    /// Writes the declared slot.
    fn write(&self) -> Json {
        let mut o = vec![
            ("role".into(), name_of(&self.role)),
            ("name".into(), Json::Str(self.name.clone())),
            ("dtype".into(), dtype_word(&self.dtype)),
            ("shape".into(), ints(&self.shape)),
        ];
        if let Some(tag) = &self.tag {
            o.push(("tag".into(), Json::Str(tag.clone())));
        }
        if !self.axes.is_empty() {
            o.push((
                "axes".into(),
                Json::Arr(self.axes.iter().map(LaneAxis::write).collect()),
            ))
        }
        if self.zeroed {
            o.push(("zeroed".into(), Json::Bool(true)));
        }
        if let Some(counts) = &self.counts {
            o.push(("counts".into(), Json::Str(counts.clone())));
        }
        if let Some(ranked) = &self.winner_of {
            o.push(("winner_of".into(), Json::Str(ranked.clone())));
        }
        if let Some(corrected) = &self.companion_of {
            o.push(("companion_of".into(), Json::Str(corrected.clone())));
        }
        if let Some(like) = &self.like {
            o.push(("like".into(), Json::Str(like.clone())))
        }
        self.facts.write(&mut o);
        Json::Obj(o)
    }
}

/// The name of a member of a closed set, as a value.
pub(super) fn name_of<T: Debug>(member: &T) -> Json {
    Json::Str(format!("{member:?}"))
}
/// A list of integers as a value.
pub(super) fn ints<T: ToString>(values: &[T]) -> Json {
    Json::Arr(values.iter().map(|n| Json::Num(n.to_string())).collect())
}
/// A list of texts as a value.
pub(super) fn texts(values: &[String]) -> Json {
    Json::Arr(values.iter().map(|s| Json::Str(s.clone())).collect())
}

impl LaneAxis {
    /// Reads an axis: both keys are optional, and an extent is at least 1.
    fn read(json: &Json) -> Result<LaneAxis, Refusal> {
        let mut keys = Keys::of(json, "axis")?;
        let axis = LaneAxis {
            label: keys.opt("label").map(|l| text_of(l, "label")).transpose()?,
            extent: keys
                .opt("extent")
                .map(|e| int_of(e, "extent"))
                .transpose()?,
        };
        keys.done()?;
        match axis.extent {
            Some(n) if n < 1 => Err(bad(format!("request key extent: {n} is not at least 1"))),
            _ => Ok(axis),
        }
    }
    /// Writes the axis.
    fn write(&self) -> Json {
        let mut o = vec![];
        if let Some(label) = &self.label {
            o.push(("label".into(), Json::Str(label.clone())))
        }
        if let Some(extent) = self.extent {
            o.push(("extent".into(), Json::Num(extent.to_string())))
        }
        Json::Obj(o)
    }
}

/// The index width a request states: a width of the integer table's index rows (32 or 64 bits), any other value refused naming
/// the widths the table has.
fn index_width_read(json: &Json) -> Result<IndexWidth, Refusal> {
    let bits = json
        .int()
        .ok_or_else(|| wrong("index_width", "not an integer"))?;
    IndexWidth::of_bits(bits).map_err(|why| wrong("index_width", &why))
}

/// The steps a request declares from its two keys: a count or `"auto"` (which needs `steps_max`), and the cap that only an auto
/// count has.
fn steps_read(steps: Option<&Json>, max: Option<&Json>) -> Result<Option<Steps>, Refusal> {
    let cap = max.map(|m| int_of(m, "steps_max")).transpose()?;
    let positive = |key: &str, n: i64| {
        if n < 1 {
            Err(bad(format!("request key {key}: {n} is not at least 1")))
        } else {
            Ok(n)
        }
    };
    match (steps, cap) {
        (None, None) => Ok(None),
        (None, Some(_)) => Err(bad("request key steps_max: without steps")),
        (Some(Json::Str(word)), Some(max)) if word == "auto" => Ok(Some(Steps::Auto {
            max: positive("steps_max", max)?,
        })),
        (Some(Json::Str(word)), None) if word == "auto" => {
            Err(bad("request key steps_max: missing for auto steps"))
        }
        (Some(_), Some(_)) => Err(bad("request key steps_max: only auto steps have one")),
        (Some(n), None) => Ok(Some(Steps::Fixed(positive("steps", int_of(n, "steps")?)?))),
    }
}

impl Member {
    /// Reads a member.
    pub(super) fn read(json: &Json) -> Result<Member, Refusal> {
        let mut keys = Keys::of(json, "member")?;
        let member = Member {
            name: text_of(keys.req("name")?, "name")?,
            sinks: list_of(keys.req("sinks")?, "sinks", |n| {
                u32::try_from(int_of(n, "sinks")?).map_err(|_| wrong("sinks", "not a node handle"))
            })?,
            declared: list_of(keys.req("declared")?, "declared", DeclaredSlot::read)?,
            force: keys
                .opt("force")
                .map(|f| member_of(&ACCESSES, f, "force"))
                .transpose()?,
            exempt: list_of(keys.req("exempt")?, "exempt", |s| text_of(s, "exempt"))?,
        };
        keys.done()?;
        slots_stated_once(&member.declared)?;
        Ok(member)
    }
    /// Writes the member.
    pub(super) fn write(&self) -> Json {
        let mut o = vec![
            ("name".into(), Json::Str(self.name.clone())),
            ("sinks".into(), ints(&self.sinks)),
            (
                "declared".into(),
                Json::Arr(self.declared.iter().map(DeclaredSlot::write).collect()),
            ),
        ];
        if let Some(force) = &self.force {
            o.push(("force".into(), name_of(force)))
        }
        o.push(("exempt".into(), texts(&self.exempt)));
        Json::Obj(o)
    }
}

/// Reads the members of a request that belong to one kernel's own lowering (its kind, single step, group, planes, settings, steps,
/// lane axes, sink axes, shared planes and broadcast pattern) into `into`, each left as it is when the request does not state it.
/// The kernel and each of its derived kernels are read by this one function.
pub(super) fn read_part(keys: &mut Keys, into: &mut KernelRequest) -> Result<(), Refusal> {
    if let Some(kind) = keys.opt("kind") {
        into.kind = RequestKind::read(kind)?;
    }
    if let Some(step) = keys.opt("one_step") {
        into.one_step = Some(Member::read(step)?);
    }
    if let Some(g) = keys.opt("group") {
        into.group = int_of(g, "group")?;
    }
    if let Some(p) = keys.opt("planes") {
        let planes = list_of(p, "planes", |n| text_of(n, "planes"))?;
        if let Some((at, plane)) = planes
            .iter()
            .enumerate()
            .find(|&(at, plane)| planes[..at].contains(plane))
        {
            return Err(bad(format!(
                "request key planes: the plane {plane} is stated twice (positions {} and {at})",
                planes.iter().position(|p| p == plane).unwrap_or(0)
            )));
        }
        into.planes = planes;
    }
    if let Some(s) = keys.opt("settings") {
        into.settings = Settings::read(s)?;
    }
    let (steps, max) = (keys.opt("steps"), keys.opt("steps_max"));
    if steps.is_some() || max.is_some() {
        into.steps = steps_read(steps, max)?;
    }
    if let Some(l) = keys.opt("lane_space") {
        into.lane_space = list_of(l, "lane_space", LaneAxis::read)?;
    }
    if let Some(l) = keys.opt("shared") {
        into.shared = list_of(l, "shared", |n| text_of(n, "shared"))?;
    }
    if let Some(l) = keys.opt("broadcast") {
        let rows = list_of(l, "broadcast", |p| {
            let mut keys = Keys::of(p, "broadcast")?;
            let plane = text_of(keys.req("plane")?, "plane")?;
            let axes = list_of(keys.req("axes")?, "axes", |b| flag_of(b, "axes"))?;
            let payload = keys
                .opt("payload")
                .map(|n| list_of(n, "payload", |e| int_of(e, "payload")))
                .transpose()?;
            keys.done()?;
            Ok((plane, axes, payload))
        })?;
        into.table_payloads = rows
            .iter()
            .filter_map(|(plane, _, payload)| Some((plane.clone(), payload.clone()?)))
            .collect();
        into.broadcast = rows
            .into_iter()
            .map(|(plane, axes, _)| (plane, axes))
            .collect();
    }
    plane_facts_agree(&declared_slots(into))
}

/// Every slot the bodies of `request` and its single step declare.
pub(super) fn declared_slots(request: &KernelRequest) -> Vec<&DeclaredSlot> {
    let members = match &request.body {
        Body::Plain(member) => std::slice::from_ref(member),
        Body::Chain(members) | Body::Fused(members) => members.as_slice(),
    };
    members
        .iter()
        .chain(request.one_step.iter())
        .flat_map(|m| m.declared.iter())
        .collect()
}

/// Reads the derived kernels of a request over the kernel `base`: each states its own per-kernel members, and what it leaves out is
/// the default of a request (its kind is the base's); two of one name and role are refused by name.
fn derived_read(json: &Json, base: &KernelRequest) -> Result<Vec<DerivedKernel>, Refusal> {
    let list = list_of(json, "derived", |one| DerivedKernel::read(one, base))?;
    for (at, kernel) in list.iter().enumerate() {
        let same =
            |other: &DerivedKernel| other.name() == kernel.name() && other.role == kernel.role;
        if list[..at].iter().any(same) {
            return Err(bad(format!(
                "request key derived: two kernels are named {} with the role {:?}",
                kernel.name(),
                kernel.role
            )));
        }
    }
    Ok(list)
}

impl Body {
    /// Reads a body: `{"Plain": member}`, `{"Chain": [members]}` or `{"Fused": [members]}`.
    fn read(json: &Json) -> Result<Body, Refusal> {
        let members = |j: &Json| {
            let list = list_of(j, "body", Member::read)?;
            let mut seen = std::collections::HashSet::new();
            match list.iter().find(|member| !seen.insert(&member.name)) {
                Some(member) => Err(bad(format!(
                    "request key body: two members are named {}",
                    member.name
                ))),
                None => Ok(list),
            }
        };
        match tagged(json, "body")? {
            ("Plain", member) => Ok(Body::Plain(Member::read(member)?)),
            ("Chain", list) => Ok(Body::Chain(members(list)?)),
            ("Fused", list) => Ok(Body::Fused(members(list)?)),
            (other, _) => Err(unknown(format!("member {other} of body"))),
        }
    }
    /// Writes the body.
    fn write(&self) -> Json {
        let one = |name: &str, list: &[Member]| {
            Json::Obj(vec![(
                name.into(),
                Json::Arr(list.iter().map(Member::write).collect()),
            )])
        };
        match self {
            Body::Plain(member) => Json::Obj(vec![("Plain".into(), member.write())]),
            Body::Chain(list) => one("Chain", list),
            Body::Fused(list) => one("Fused", list),
        }
    }
}

impl IndexSet {
    /// Reads an index set.
    fn read(json: &Json) -> Result<IndexSet, Refusal> {
        let mut keys = Keys::of(json, "lanes")?;
        let bits = match int_of(keys.req("bits")?, "bits")? {
            32 => MapBits::B32,
            64 => MapBits::B64,
            _ => return Err(wrong("bits", "not 32 or 64")),
        };
        let set = IndexSet {
            bits,
            prefix: flag_of(keys.req("prefix")?, "prefix")?,
        };
        keys.done()?;
        Ok(set)
    }
    /// Writes the index set.
    fn write(&self) -> Json {
        let bits = if self.bits == MapBits::B64 {
            "64"
        } else {
            "32"
        };
        Json::Obj(vec![
            ("bits".into(), Json::Num(bits.into())),
            ("prefix".into(), Json::Bool(self.prefix)),
        ])
    }
}

impl RequestKind {
    /// Reads a kind.
    fn read(json: &Json) -> Result<RequestKind, Refusal> {
        let mut keys = Keys::of(json, "kind")?;
        let guard = match keys.req("guard")? {
            Json::Str(s) if s == "Default" => Guard::Default,
            Json::Str(s) if s == "DataOnly" => Guard::DataOnly,
            other => match tagged(other, "guard")? {
                ("Masks", masks) => Guard::Masks(list_of(masks, "guard", |m| text_of(m, "guard"))?),
                (name, _) => return Err(unknown(format!("member {name} of guard"))),
            },
        };
        let kind = RequestKind {
            guard,
            active_set: flag_of(keys.req("active_set")?, "active_set")?,
            runtime_set: false,
            lanes: keys.opt("lanes").map(IndexSet::read).transpose()?,
            sink: sink_of(keys.req("sink")?)?,
        };
        keys.done()?;
        Ok(kind)
    }
    /// Writes the kind.
    pub(super) fn write(&self) -> Json {
        let guard = match &self.guard {
            Guard::Default => Json::Str("Default".into()),
            Guard::DataOnly => Json::Str("DataOnly".into()),
            Guard::Masks(masks) => Json::Obj(vec![("Masks".into(), texts(masks))]),
        };
        let sink = match &self.sink {
            SinkPolicy::Plain => Json::Str("Plain".into()),
            SinkPolicy::Compensated {
                plane,
                output_slot,
                output_names,
            } => {
                let mut o = vec![("plane".into(), Json::Str(plane.clone()))];
                if let Some(slot) = output_slot {
                    o.push(("output_slot".into(), Json::Str(slot.clone())))
                }
                o.push(("output_names".into(), texts(output_names)));
                Json::Obj(vec![("Compensated".into(), Json::Obj(o))])
            }
        };
        Json::Obj(vec![
            ("guard".into(), guard),
            ("active_set".into(), Json::Bool(self.active_set)),
            (
                "lanes".into(),
                self.lanes.map_or(Json::Null, |set| set.write()),
            ),
            ("sink".into(), sink),
        ])
    }
}

/// Reads a sink policy: `"Plain"` or `{"Compensated": {plane, output_slot?, output_names}}`.
fn sink_of(json: &Json) -> Result<SinkPolicy, Refusal> {
    if matches!(json, Json::Str(s) if s == "Plain") {
        return Ok(SinkPolicy::Plain);
    }
    match tagged(json, "sink")? {
        ("Compensated", body) => {
            let mut keys = Keys::of(body, "sink")?;
            let policy = SinkPolicy::Compensated {
                plane: text_of(keys.req("plane")?, "plane")?,
                output_slot: keys
                    .opt("output_slot")
                    .map(|s| text_of(s, "output_slot"))
                    .transpose()?,
                output_names: list_of(keys.req("output_names")?, "output_names", |n| {
                    text_of(n, "output_names")
                })?,
            };
            keys.done()?;
            Ok(policy)
        }
        (name, _) => Err(unknown(format!("member {name} of sink"))),
    }
}

/// The value of a setting, refused by name and value when it lies outside `low..=high`.
fn in_range(key: &str, value: i64, low: i64, high: i64) -> Result<i64, Refusal> {
    if (low..=high).contains(&value) {
        Ok(value)
    } else {
        Err(wrong(key, &format!("{value} is outside {low} to {high}")))
    }
}

impl Settings {
    /// Reads the settings; every key is optional and has its default.
    pub(super) fn read(json: &Json) -> Result<Settings, Refusal> {
        let mut keys = Keys::of(json, "settings")?;
        let pair = |j: &Json| match j.arr() {
            [a, b] => Ok((int_of(a, "launch_bounds")?, int_of(b, "launch_bounds")?)),
            _ => Err(wrong("launch_bounds", "not a pair")),
        };
        let settings = Settings {
            fold_form: match keys.opt("fold_form") {
                Some(form) => member_of(&FOLD_FORMS, form, "fold_form")?,
                None => FoldForm::default(),
            },
            wide_form: match keys.opt("wide_form") {
                Some(form) => member_of(&WIDE_FORMS, form, "wide_form")?,
                None => WideForm::default(),
            },
            linalg_form: match keys.opt("linalg_form") {
                Some(form) => member_of(&LINALG_FORMS, form, "linalg_form")?,
                None => LinalgForm::default(),
            },
            route_to_ordered: match keys.opt("route_to_ordered") {
                Some(f) => flag_of(f, "route_to_ordered")?,
                None => false,
            },
            launch_bounds: keys
                .opt("launch_bounds")
                .map(pair)
                .transpose()?
                .map(|(threads, blocks)| {
                    Ok((
                        in_range("launch_bounds threads", threads, 1, i64::from(i32::MAX))?,
                        in_range("launch_bounds blocks", blocks, 1, i64::from(i32::MAX))?,
                    ))
                })
                .transpose()?,
            fold_rows: keys
                .opt("fold_rows")
                .map(|k| in_range("fold_rows", int_of(k, "fold_rows")?, 1, i64::from(i32::MAX)))
                .transpose()?,
            warps: match keys.opt("warps") {
                Some(w) => in_range("warps", int_of(w, "warps")?, 1, i64::from(i32::MAX))?,
                None => aether_contract::types::DEFAULT_WARPS,
            },
            team_threads: match keys.opt("team_threads") {
                Some(t) => in_range(
                    "team_threads",
                    int_of(t, "team_threads")?,
                    0,
                    i64::from(i32::MAX),
                )?,
                None => 0,
            },
            exports: keys.opt("exports").map(layout_sizes).transpose()?,
            literal_table: match keys.opt("literal_table") {
                Some(f) => flag_of(f, "literal_table")?,
                None => false,
            },
            auto_segmented_set: match keys.opt("auto_segmented_set") {
                Some(f) => flag_of(f, "auto_segmented_set")?,
                None => false,
            },
            fast_entries: match keys.opt("fast_entries") {
                Some(f) => flag_of(f, "fast_entries")?,
                None => false,
            },
        };
        keys.done()?;
        Ok(settings)
    }
    /// Writes the settings, leaving out what has its default.
    pub(super) fn write(&self) -> Json {
        let mut o: Vec<(String, Json)> = vec![];
        if self.fold_form != FoldForm::default() {
            o.push(("fold_form".into(), name_of(&self.fold_form)))
        }
        if self.wide_form != WideForm::default() {
            o.push(("wide_form".into(), name_of(&self.wide_form)))
        }
        if self.linalg_form != LinalgForm::default() {
            o.push(("linalg_form".into(), name_of(&self.linalg_form)))
        }
        if self.route_to_ordered {
            o.push(("route_to_ordered".into(), Json::Bool(true)))
        }
        if let Some((a, b)) = self.launch_bounds {
            o.push(("launch_bounds".into(), ints(&[a, b])))
        }
        if let Some(k) = self.fold_rows {
            o.push(("fold_rows".into(), Json::Num(k.to_string())))
        }
        if self.warps != aether_contract::types::DEFAULT_WARPS {
            o.push(("warps".into(), Json::Num(self.warps.to_string())))
        }
        if self.team_threads != 0 {
            o.push((
                "team_threads".into(),
                Json::Num(self.team_threads.to_string()),
            ))
        }
        if let Some(sizes) = &self.exports {
            o.push(("exports".into(), ints(sizes)))
        }
        if self.literal_table {
            o.push(("literal_table".into(), Json::Bool(true)))
        }
        if self.auto_segmented_set {
            o.push(("auto_segmented_set".into(), Json::Bool(true)))
        }
        if self.fast_entries {
            o.push(("fast_entries".into(), Json::Bool(true)))
        }
        Json::Obj(o)
    }
}

impl KernelRequest {
    /// The request a JSON text describes: a key or a member this build does not know is
    /// refused by name.
    pub fn from_json(source: &str) -> Result<KernelRequest, Refusal> {
        let parsed = Contract::parse(source)?;
        let mut keys = Keys::of(&parsed.0, "request")?;
        if keys.opt("cards").is_some() {
            return Err(bad(format!("lower: {}", facts::CARDS_COMPILED_IN)));
        }
        let mut request = KernelRequest {
            name: kernel_name(keys.req("name")?)?,
            scalar: member_of(&SCALARS, keys.req("scalar")?, "scalar")?,
            target: text_of(keys.req("target")?, "target")?,
            kind: RequestKind::read(keys.req("kind")?)?,
            body: Body::read(keys.req("body")?)?,
            one_step: None,
            derived: vec![],
            group: aether_contract::types::DEFAULT_GROUP,
            planes: vec![],
            settings: Settings::read(&Json::Obj(vec![]))?,
            image_format: keys
                .opt("image_format")
                .map(|f| text_of(f, "image_format"))
                .transpose()?,
            steps: None,
            lane_space: vec![],
            shared: vec![],
            broadcast: vec![],
            table_payloads: vec![],
            facts: String::new(),
            machine: keys.opt("machine").map(machine_read).transpose()?,
            exports_block: match keys.opt("exports_block") {
                Some(flag) => flag_of(flag, "exports_block")?,
                None => true,
            },
            companions: match keys.opt("companions") {
                Some(list) => distinct(
                    "companions",
                    list_of(list, "companions", |t| text_of(t, "companions"))?,
                )?,
                None => vec![],
            },
            peer: keys.opt("peer").map(peer_read).transpose()?,
            writers: vec![],
            reserved_names: vec![],
            relations: match keys.opt("relations") {
                Some(list) => relations_read(list)?,
                None => vec![],
            },
            derivative: keys.opt("derivative").map(derivative_read).transpose()?,
            reads_first: keys
                .opt("reads_first")
                .map(reads_first_read)
                .transpose()?
                .unwrap_or_default(),
            index_width: keys.opt("index_width").map(index_width_read).transpose()?,
            run_stores: keys
                .opt("run_stores")
                .map(run_stores_read)
                .transpose()?
                .unwrap_or_default(),
            refine: keys.opt("refine").map(refine_read).transpose()?,
            lanes: keys
                .opt("lanes")
                .map(lanes_read)
                .transpose()?
                .unwrap_or_default(),
            build: keys
                .opt("build")
                .map(build_read)
                .transpose()?
                .unwrap_or_default(),
        };
        let stated = keys
            .opt("reserved_names")
            .map(|list| list_of(list, "reserved_names", |n| text_of(n, "reserved_names")))
            .transpose()?;
        request.reserved_names = reserved_names(request.machine.as_ref(), stated)?;
        request.writers = writers_read(keys.opt("writers"), &request)?;
        read_part(&mut keys, &mut request)?;
        if let Some(list) = keys.opt("derived") {
            request.derived = derived_read(list, &request)?;
        }
        keys.done()?;
        Ok(request)
    }

    /// The members of the request that belong to one kernel's own lowering, as `read_part` reads them.
    pub(super) fn part_members(&self) -> Vec<(String, Json)> {
        let mut o: Vec<(String, Json)> = vec![];
        if let Some(step) = &self.one_step {
            o.push(("one_step".into(), step.write()))
        }
        if !self.planes.is_empty() {
            o.push(("planes".into(), texts(&self.planes)))
        }
        if self.group != aether_contract::types::DEFAULT_GROUP {
            o.push(("group".into(), Json::Num(self.group.to_string())))
        }
        match self.steps {
            Some(Steps::Fixed(n)) => o.push(("steps".into(), Json::Num(n.to_string()))),
            Some(Steps::Auto { max }) => {
                o.push(("steps".into(), Json::Str("auto".into())));
                o.push(("steps_max".into(), Json::Num(max.to_string())))
            }
            None => {}
        }
        if !self.lane_space.is_empty() {
            let axes = self.lane_space.iter().map(LaneAxis::write).collect();
            o.push(("lane_space".into(), Json::Arr(axes)))
        }
        if !self.shared.is_empty() {
            o.push(("shared".into(), texts(&self.shared)))
        }
        if !self.broadcast.is_empty() {
            let planes = self.broadcast.iter().map(|(plane, axes)| {
                let mut row = vec![
                    ("plane".into(), Json::Str(plane.clone())),
                    (
                        "axes".into(),
                        Json::Arr(axes.iter().map(|b| Json::Bool(*b)).collect()),
                    ),
                ];
                if let Some((_, payload)) = self.table_payloads.iter().find(|(p, _)| p == plane) {
                    row.push(("payload".into(), ints(payload)));
                }
                Json::Obj(row)
            });
            o.push(("broadcast".into(), Json::Arr(planes.collect())))
        }
        o.push(("settings".into(), self.settings.write()));
        o
    }

    /// The request as JSON text.
    pub fn to_json(&self) -> String {
        let mut o: Vec<(String, Json)> = vec![
            ("name".into(), Json::Str(self.name.clone())),
            ("scalar".into(), name_of(&self.scalar)),
            ("target".into(), Json::Str(self.target.clone())),
            ("kind".into(), self.kind.write()),
            ("body".into(), self.body.write()),
        ];
        if !self.derived.is_empty() {
            o.push((
                "derived".into(),
                Json::Arr(self.derived.iter().map(DerivedKernel::write).collect()),
            ))
        }
        if let Some(form) = &self.image_format {
            o.push(("image_format".into(), Json::Str(form.clone())))
        }
        o.extend(self.part_members());
        if let Some(machine) = &self.machine {
            o.push(("machine".into(), machine.clone()))
        }
        if !self.exports_block {
            o.push(("exports_block".into(), Json::Bool(false)))
        }
        if !self.companions.is_empty() {
            o.push(("companions".into(), texts(&self.companions)))
        }
        if let Some((leader, record)) = &self.peer {
            o.push((
                "peer".into(),
                Json::Obj(vec![(leader.clone(), record.put())]),
            ))
        }
        if !self.writers.is_empty() {
            let records = self
                .writers
                .iter()
                .map(|(id, record)| (id.clone(), Json::Str(record.to_text())));
            o.push(("writers".into(), Json::Obj(records.collect())));
        }
        if !self.reserved_names.is_empty() {
            o.push(("reserved_names".into(), texts(&self.reserved_names)))
        }
        if !self.relations.is_empty() {
            let rows = self.relations.iter().map(|r| {
                Json::Obj(vec![
                    ("plane".into(), Json::Str(r.plane.clone())),
                    ("of".into(), Json::Str(r.of.clone())),
                    ("kind".into(), Json::Str(r.kind.word().into())),
                ])
            });
            o.push(("relations".into(), Json::Arr(rows.collect())))
        }
        if let Some(tag) = &self.derivative {
            o.push(("derivative".into(), tag.write()))
        }
        if !self.reads_first.is_empty() {
            o.push(("reads_first".into(), texts(&self.reads_first)))
        }
        if let Some(width) = self.index_width {
            o.push(("index_width".into(), Json::Num(width.bits().to_string())));
        }
        if !self.run_stores.is_empty() {
            o.push(("run_stores".into(), texts(&self.run_stores)))
        }
        if let Some(refine) = &self.refine {
            o.push(("refine".into(), refine.write()));
        }
        if !self.lanes.is_empty() {
            o.push((
                "lanes".into(),
                Json::Arr(self.lanes.iter().map(FusedLane::write).collect()),
            ))
        }
        if let Some(build) = self.build.write() {
            o.push(("build".into(), build))
        }
        Json::Obj(o).to_text()
    }
}

impl KernelAnswer {
    /// The answer as JSON text.
    pub fn to_json(&self) -> String {
        let text = |t: &TargetText| {
            let mut o: Vec<(String, Json)> = vec![
                ("key".into(), Json::Str(t.key.clone())),
                ("text".into(), Json::Str(t.text.clone())),
                ("body".into(), Json::Str(t.body.clone())),
                ("entry".into(), Json::Str(t.entry.clone())),
                ("symbol".into(), Json::Str(t.facts.symbol.clone())),
                ("mode".into(), Json::Str(t.mode.clone())),
                ("vectorised".into(), Json::Bool(t.vectorised)),
            ];
            o.push(("facts".into(), written_facts(&t.facts)));
            if let Some(b) = &t.thread_box {
                o.push((
                    "box".into(),
                    Json::Obj(vec![
                        ("axis".into(), Json::Num(b.axis.unwrap_or(0).to_string())),
                        ("T".into(), Json::Num(b.t.to_string())),
                        ("stride".into(), Json::Num(b.stride.to_string())),
                    ]),
                ))
            }
            Json::Obj(o)
        };
        let unit = |u: &UnitAnswer| {
            let mut o = vec![
                (
                    "texts".into(),
                    Json::Arr(u.texts.iter().map(text).collect()),
                ),
                ("meta".into(), u.meta.put()),
            ];
            if !u.defines.is_empty() {
                let mut by_target: Vec<(String, Json)> = vec![];
                for (name, define) in &u.defines {
                    match by_target.iter_mut().find(|(n, _)| n == name) {
                        Some((_, Json::Arr(list))) => list.push(Json::Str(define.clone())),
                        _ => by_target
                            .push((name.clone(), Json::Arr(vec![Json::Str(define.clone())]))),
                    }
                }
                o.push(("defines".into(), Json::Obj(by_target)));
            }
            if let Some(found) = &u.contraction {
                o.push(("contraction".into(), found.put()));
            }
            if let Some(description) = &u.description {
                if let Ok(written) = Contract::parse(description) {
                    o.push(("description".into(), written.0));
                }
            }
            Json::Obj(o)
        };
        let mut members = vec![
            (
                "units".into(),
                Json::Arr(self.units.iter().map(unit).collect()),
            ),
            ("meta_source".into(), Json::Str(self.meta_source.clone())),
            (
                "working_set_bytes".into(),
                Json::Num(self.working_set_bytes.to_string()),
            ),
            (
                "wide_class".into(),
                self.wide_class.clone().map_or(Json::Null, Json::Str),
            ),
            ("steps_reverse".into(), self.steps_reverse.put()),
            ("dispatch_costs".into(), self.dispatch_costs.put()),
            ("peer".into(), self.peer.put()),
        ];
        if let Some(build) = self.build.write() {
            members.push(("build".into(), build));
        }
        if let Some(machine) = &self.machine {
            members.push(("machine".into(), Json::Str(machine.clone())));
        }
        if !self.builds.is_empty() {
            let calls = self.builds.iter().map(|call| {
                Json::Obj(vec![
                    ("aerie".into(), Json::Str(call.aerie.clone())),
                    ("backend".into(), Json::Str(call.backend.clone())),
                    ("unit".into(), Json::Str(call.unit.clone())),
                    ("ask".into(), call.ask.clone()),
                ])
            });
            members.push(("builds".into(), Json::Arr(calls.collect())));
        }
        Json::Obj(members).to_text()
    }

    /// The answer a JSON text describes (what a caller reads back).
    pub fn from_json(source: &str) -> Result<KernelAnswer, Refusal> {
        let parsed = Contract::parse(source)?;
        let mut keys = Keys::of(&parsed.0, "answer")?;
        let read_text = |j: &Json| -> Result<TargetText, Refusal> {
            let mut k = Keys::of(j, "text")?;
            let thread_box = match k.opt("box") {
                None => None,
                Some(b) => {
                    let mut bk = Keys::of(b, "box")?;
                    let found = ThreadBox {
                        axis: Some(int_of(bk.req("axis")?, "axis")?),
                        t: int_of(bk.req("T")?, "T")?,
                        stride: int_of(bk.req("stride")?, "stride")?,
                    };
                    bk.done()?;
                    Some(found)
                }
            };
            let symbol = text_of(k.req("symbol")?, "symbol")?;
            let text = TargetText {
                key: text_of(k.req("key")?, "key")?,
                text: text_of(k.req("text")?, "text")?,
                body: text_of(k.req("body")?, "body")?,
                entry: text_of(k.req("entry")?, "entry")?,
                facts: read_written_facts(k.req("facts")?, symbol)?,
                mode: text_of(k.req("mode")?, "mode")?,
                vectorised: flag_of(k.req("vectorised")?, "vectorised")?,
                thread_box,
            };
            k.done()?;
            Ok(text)
        };
        let read_unit = |j: &Json| -> Result<UnitAnswer, Refusal> {
            let mut k = Keys::of(j, "unit")?;
            let mut defines = vec![];
            if let Some(Json::Obj(by_target)) = k.opt("defines") {
                for (name, list) in by_target {
                    // the writer names a target as the library that serves it does: the name is carried as stated
                    for define in list_of(list, "defines", |d| text_of(d, "defines"))? {
                        defines.push((name.clone(), define));
                    }
                }
            }
            let unit = UnitAnswer {
                own_form: None,
                texts: list_of(k.req("texts")?, "texts", read_text)?,
                meta: UnitMeta::get(k.opt("meta"), "meta")?,
                defines,
                contraction: Option::<Contraction>::get(k.opt("contraction"), "contraction")?,
                description: k
                    .opt("description")
                    .map(|written| {
                        let text = written.to_text();
                        Description::from_json(&text)
                            .map(|_| text)
                            .map_err(|why| wrong("description", &why.message))
                    })
                    .transpose()?,
            };
            k.done()?;
            Ok(unit)
        };
        let units = list_of(keys.req("units")?, "units", read_unit)?;
        let meta_source = text_of(keys.req("meta_source")?, "meta_source")?;
        let working_set_bytes = int_of(keys.req("working_set_bytes")?, "working_set_bytes")?;
        let wide_class = keys
            .opt("wide_class")
            .map(|name| text_of(name, "wide_class"))
            .transpose()?;
        let steps_reverse = StepsPair::get(keys.opt("steps_reverse"), "steps_reverse")?;
        let dispatch_costs =
            Option::<DispatchCosts>::get(keys.opt("dispatch_costs"), "dispatch_costs")?;
        let peer = Option::<PeerRecord>::get(keys.opt("peer"), "peer")?;
        let build = keys
            .opt("build")
            .map(build_read)
            .transpose()?
            .unwrap_or_default();
        let machine = keys
            .opt("machine")
            .map(|m| text_of(m, "machine"))
            .transpose()?;
        let builds = match keys.opt("builds") {
            Some(list) => list_of(list, "builds", |call| {
                let mut k = Keys::of(call, "build call")?;
                let found = BuildCall {
                    aerie: text_of(k.req("aerie")?, "aerie")?,
                    backend: text_of(k.req("backend")?, "backend")?,
                    unit: text_of(k.req("unit")?, "unit")?,
                    ask: k.req("ask")?.clone(),
                };
                k.done()?;
                Ok(found)
            })?,
            None => vec![],
        };
        keys.done()?;
        Ok(KernelAnswer {
            units,
            meta_source,
            working_set_bytes,
            wide_class,
            steps_reverse,
            dispatch_costs,
            peer,
            build,
            machine,
            builds,
        })
    }
}

#[cfg(test)]
mod tests {
    //! The request round-trips, and the reader is strict.
    use super::*;

    /// A plain host request.
    fn request() -> KernelRequest {
        KernelRequest {
            name: "k".into(),
            scalar: Scalar::Float64,
            target: "host".into(),
            kind: RequestKind {
                guard: Guard::Masks(vec!["m".into()]),
                active_set: false,
                runtime_set: false,
                lanes: None,
                sink: SinkPolicy::Plain,
            },
            body: Body::Plain(Member {
                name: "k".into(),
                sinks: vec![3],
                declared: vec![DeclaredSlot {
                    role: Role::Mutable,
                    name: "out".into(),
                    dtype: Dtype::F64,
                    shape: vec![2],
                    tag: None,
                    zeroed: false,
                    counts: None,
                    like: None,
                    facts: PlaneFacts::default(),
                    winner_of: None,
                    companion_of: None,
                    axes: vec![
                        LaneAxis {
                            label: Some("i".into()),
                            extent: None,
                        },
                        LaneAxis {
                            label: Some("k".into()),
                            extent: Some(3),
                        },
                    ],
                }],
                force: None,
                exempt: vec![],
            }),
            one_step: None,
            derived: vec![],
            group: 1,
            planes: vec![],
            settings: Settings::read(&Json::Obj(vec![])).unwrap(),
            image_format: None,
            steps: None,
            lane_space: vec![],
            shared: vec![],
            broadcast: vec![],
            table_payloads: vec![],
            facts: String::new(),
            machine: None,
            exports_block: true,
            companions: vec![],
            peer: None,
            writers: vec![],
            reserved_names: vec![],
            relations: vec![],
            derivative: None,
            reads_first: vec![],
            index_width: None,
            run_stores: vec![],
            refine: None,
            lanes: vec![],
            build: BuildAsk::default(),
        }
    }

    #[test]
    fn a_slot_the_run_makes_states_the_plane_it_takes_its_extents_from() {
        let slot = DeclaredSlot {
            like: Some("bar_y".into()),
            winner_of: Some("bar_y_run".into()),
            ..DeclaredSlot::lookup("bar_y_winner", Dtype::integer("uint32"))
        };
        assert_eq!(DeclaredSlot::read(&slot.write()).unwrap(), slot);
    }

    /// Oracle: the integer table, which has a `uint64` plane row: a winner plane of 64-bit lane numbers reads back as written, and a
    /// dtype word that names no row is refused naming the word.
    #[test]
    fn a_winner_plane_of_64_bit_lane_numbers_reads_back_and_an_unknown_dtype_word_is_refused_by_name(
    ) {
        let slot = DeclaredSlot {
            like: Some("bar_y".into()),
            winner_of: Some("bar_y_run".into()),
            ..DeclaredSlot::lookup("bar_y_winner", Dtype::integer("uint64"))
        };
        assert_eq!(DeclaredSlot::read(&slot.write()).unwrap(), slot);
        let Json::Obj(members) = slot.write() else {
            panic!("a slot is written as an object")
        };
        for word in ["Uint16", "uint64", "Integer"] {
            let unknown = members
                .iter()
                .cloned()
                .map(|(key, value)| match key.as_str() {
                    "dtype" => (key, Json::Str(word.into())),
                    _ => (key, value),
                })
                .collect();
            let refused = DeclaredSlot::read(&Json::Obj(unknown)).unwrap_err();
            assert!(refused.reason.contains(word), "{}", refused.reason);
        }
    }

    #[test]
    fn a_slot_that_holds_a_correction_states_the_plane_it_corrects() {
        let slot = DeclaredSlot {
            companion_of: Some("total".into()),
            ..DeclaredSlot::lookup("rounding", Dtype::F64)
        };
        assert_eq!(DeclaredSlot::read(&slot.write()).unwrap(), slot);
    }

    #[test]
    fn the_segmented_set_of_an_automatic_group_is_asked_for_by_a_setting_that_is_absent_by_default()
    {
        let none = Settings::read(&Json::Obj(vec![])).unwrap();
        assert!(!none.auto_segmented_set);
        assert_eq!(none.write(), Json::Obj(vec![]));
        let asked = Json::Obj(vec![("auto_segmented_set".into(), Json::Bool(true))]);
        let read = Settings::read(&asked).unwrap();
        assert!(read.auto_segmented_set);
        assert_eq!(read.write(), asked);
        let not_a_flag = Json::Obj(vec![("auto_segmented_set".into(), Json::Num("1".into()))]);
        assert!(Settings::read(&not_a_flag).is_err());
    }

    #[test]
    fn a_request_that_states_cards_is_refused_by_name() {
        let stated =
            request()
                .to_json()
                .replacen('{', "{\"cards\": {\"numbers.json\": \"{}\"}, ", 1);
        let why = KernelRequest::from_json(&stated).unwrap_err();
        assert!(
            why.reason.contains(crate::facts::CARDS_COMPILED_IN),
            "{}",
            why.reason
        );
        assert_eq!(why.kind, aether_contract::refuse::RefusalKind::BadRequest);
    }

    #[test]
    fn the_exports_block_is_on_unless_the_request_turns_it_off() {
        let plain = request();
        assert!(plain.exports_block && !plain.to_json().contains("exports_block"));
        let off = KernelRequest {
            exports_block: false,
            ..plain
        };
        let text = off.to_json();
        assert!(text.contains("\"exports_block\":false"));
        assert_eq!(KernelRequest::from_json(&text).unwrap(), off);
    }

    #[test]
    fn the_declared_members_round_trip_and_are_range_checked_by_name() {
        let mut full = request();
        full.steps = Some(Steps::Auto { max: 64 });
        full.image_format = Some("Blob".into());
        full.lane_space = vec![LaneAxis {
            label: Some("a".into()),
            extent: Some(3),
        }];
        full.shared = vec!["w".into()];
        full.broadcast = vec![
            ("m".into(), vec![true, false]),
            ("t".into(), vec![false, true]),
        ];
        full.table_payloads = vec![("t".into(), vec![3])];
        let text = full.to_json();
        assert_eq!(KernelRequest::from_json(&text).unwrap(), full);
        let cases = [
            ("\"steps_max\":64", "\"steps_max\":0", "steps_max"),
            ("\"extent\":3", "\"extent\":0", "extent"),
            (
                "\"steps\":\"auto\",\"steps_max\":64",
                "\"steps\":\"auto\"",
                "steps_max",
            ),
        ];
        for (from, to, member) in cases {
            let why = KernelRequest::from_json(&text.replace(from, to)).unwrap_err();
            assert!(why.reason.contains(member), "{}", why.reason);
        }
        let device = text
            .replace("\"Host\"", "\"Device\"")
            .replace("\"image_format\":\"Blob\",", "");
        // a device request that names no image form is read: the backend that builds the artifact refuses it (the replay test
        // the_device_library_names_the_form_of_its_artifact_and_refuses_the_others)
        assert!(KernelRequest::from_json(&device).is_ok());
    }

    #[test]
    fn the_fast_entry_setting_is_a_flag_that_is_written_only_when_set() {
        let on =
            Settings::read(&Json::Obj(vec![("fast_entries".into(), Json::Bool(true))])).unwrap();
        assert!(on.fast_entries);
        assert!(on.write().to_text().contains("\"fast_entries\":true"));
        let off = Settings::read(&Json::Obj(vec![])).unwrap();
        assert!(!off.fast_entries && !off.write().to_text().contains("fast_entries"));
        let why = Settings::read(&Json::Obj(vec![(
            "fast_entries".into(),
            Json::Num("1".into()),
        )]))
        .unwrap_err();
        assert!(why.reason.contains("fast_entries"), "{}", why.reason);
    }

    #[test]
    fn a_setting_out_of_range_is_a_bad_request_naming_the_member_and_the_value() {
        /// A setting set out of range, the member the refusal names and the value it quotes.
        type Case<'a> = (&'a dyn Fn(&mut Settings), &'a str, &'a str);
        let cases: [Case; 5] = [
            (&|s| s.warps = 0, "warps", "0"),
            (&|s| s.team_threads = -4, "team_threads", "-4"),
            (
                &|s| s.launch_bounds = Some((0, 1)),
                "launch_bounds threads",
                "0",
            ),
            (
                &|s| s.launch_bounds = Some((128, 0)),
                "launch_bounds blocks",
                "0",
            ),
            (&|s| s.fold_rows = Some(0), "fold_rows", "0"),
        ];
        for (set, member, value) in cases {
            let mut bad = request();
            set(&mut bad.settings);
            let why = KernelRequest::from_json(&bad.to_json()).unwrap_err();
            assert_eq!(why.kind, aether_contract::refuse::RefusalKind::BadRequest);
            assert!(
                why.reason.contains(member) && why.reason.contains(value),
                "{}",
                why.reason
            );
        }
        let mut fine = request();
        fine.settings.launch_bounds = Some((128, 2));
        fine.settings.warps = 4;
        assert!(KernelRequest::from_json(&fine.to_json()).is_ok());
    }

    #[test]
    fn a_sink_that_is_no_node_of_the_context_is_a_bad_request_not_a_panic() {
        let mut bad = request();
        if let Body::Plain(member) = &mut bad.body {
            member.sinks = vec![7];
        }
        let table = crate::door::table::<crate::testing::TestHost>();
        // SAFETY: `ctx_new` takes nothing and answers a context this test frees once.
        let ctx = unsafe { (table.ctx_new)() }.cast::<raptor_ir::record::Ctx>();
        let why = crate::lower::lower(
            &crate::testing::TestHost,
            ctx,
            &bad.to_json(),
            &crate::testing::host_writer_facts(),
        )
        .unwrap_err();
        // SAFETY: `ctx` came from this table's `ctx_new` and is freed once.
        unsafe { (table.ctx_free)(ctx.cast()) };
        assert_eq!(why.kind, aether_contract::refuse::RefusalKind::BadRequest);
        assert!(
            why.reason.contains("sinks") && why.reason.contains('7'),
            "{}",
            why.reason
        );
    }

    #[test]
    fn a_team_op_inside_a_loop_of_the_body_is_a_named_refusal_not_a_fault() {
        let table = crate::door::table::<crate::testing::TestHost>();
        // SAFETY: `ctx_new` takes nothing and answers a context this test frees once.
        let ctx = unsafe { (table.ctx_new)() }.cast::<raptor_ir::record::Ctx>();
        // SAFETY: `ctx` came from this table's `ctx_new`; nothing else holds it until it is freed below.
        let c = unsafe { &mut *ctx };
        let leaf = |c: &mut raptor_ir::record::Ctx, role: &str, name: &str, shape: &[i64]| {
            let fields = format!("(('kind', 'vocab_read'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))");
            c.make("Leaf", "f64", shape, None, &[], &fields).unwrap()
        };
        let (a, b) = (
            leaf(c, "plane_in", "A", &[40, 40]),
            leaf(c, "plane_in", "b", &[40]),
        );
        let index = c
            .make(
                "LoopIndex",
                "int32",
                &[],
                None,
                &[],
                "(('depth', 0), ('name', '_'), ('bounds', (0, 3)))",
            )
            .unwrap();
        let carry = c
            .make(
                "LoopCarry",
                "f64",
                &[40],
                None,
                &[],
                "(('depth', 0), ('slot', 0), ('name', 's'))",
            )
            .unwrap();
        let op = "(('kind', 'chol'), ('literal', None))";
        let factor = c.make("Op", "f64", &[40, 40], None, &[a], op).unwrap();
        let solve = "(('kind', 'cho_solve'), ('literal', None))";
        let next = c
            .make("Op", "f64", &[40], None, &[factor, carry], solve)
            .unwrap();
        let assign = "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'))";
        let store = c
            .make("Assign", "f64", &[40], None, &[next], assign)
            .unwrap();
        let parts = raptor_ir::build::LoopParts {
            index,
            carries: &[carry],
            inits: &[b],
            nexts: &[next],
            range: (0, 3, 1),
            body_sinks: &[store],
            exit_cond: None,
            exit_values: &[],
            count: None,
            count_tail: false,
            dynamic: None,
        };
        let looped = c.build_loop(&parts).unwrap();
        let mut asked = request();
        if let Body::Plain(member) = &mut asked.body {
            member.sinks = vec![looped];
            member.declared.clear();
        }
        let why = crate::lower::lower(
            &crate::testing::TestHost,
            ctx,
            &asked.to_json(),
            &crate::testing::host_writer_facts(),
        )
        .unwrap_err();
        // SAFETY: `ctx` came from this table's `ctx_new` and is freed once.
        unsafe { (table.ctx_free)(ctx.cast()) };
        assert_ne!(
            why.kind,
            aether_contract::refuse::RefusalKind::Fault,
            "{}",
            why.reason
        );
        assert!(
            why.reason.contains("cannot sit inside a loop of the body"),
            "{}",
            why.reason
        );
    }

    /// A request names its scalar by one of the three closed names; any other is refused by name, so a caller keeps no list of its own.
    #[test]
    fn a_scalar_the_library_does_not_know_is_refused_by_name() {
        let text = |scalar: &str| {
            format!(
                r#"{{"name": "k", "scalar": "{scalar}", "target": "host", "kind": {{"guard": "Default", "active_set": false, "sink": "Plain"}}, "body": {{"Plain": {{"name": "k", "sinks": [0], "declared": [], "exempt": []}}}}}}"#
            )
        };
        for known in ["Float64", "Float32", "Banded"] {
            KernelRequest::from_json(&text(known)).unwrap();
        }
        let why = KernelRequest::from_json(&text("Float128")).unwrap_err();
        assert_eq!(why.kind, aether_contract::refuse::RefusalKind::BadRequest);
        assert_eq!(why.reason, "not in this build: member Float128 of scalar");
    }

    #[test]
    fn an_answer_carries_its_wide_class_name_or_none_through_its_text() {
        for wide_class in [Some("sm61".to_string()), None] {
            let answer = KernelAnswer {
                units: vec![],
                meta_source: String::new(),
                working_set_bytes: 0,
                wide_class,
                steps_reverse: Default::default(),
                dispatch_costs: Some(super::super::unit_meta::DispatchCosts {
                    launch_us: Some(2.7),
                    ..Default::default()
                }),
                peer: Some(PeerRecord {
                    units: vec!["k".into()],
                    ..Default::default()
                }),
                build: BuildAsk::default(),
                machine: Some("{}".into()),
                builds: vec![BuildCall {
                    aerie: "lib".into(),
                    backend: "lib".into(),
                    unit: "k".into(),
                    ask: Json::Obj(vec![]),
                }],
            };
            assert_eq!(KernelAnswer::from_json(&answer.to_json()).unwrap(), answer);
        }
    }

    /// Oracle: the record written by hand below, the shape the answer's reader documents.
    #[test]
    fn a_unit_answer_carries_its_contraction_through_its_text() {
        use super::super::card::ContractionRoute;
        use super::super::unit_meta::{Gemm, GemmCall};
        let contraction = |route: ContractionRoute| Contraction {
            route: route.word().into(),
            products: Gemm {
                lane_fanin: 0,
                calls: vec![GemmCall {
                    a_rows: 8,
                    a_cols: 5,
                    b_rows: 8,
                    b_cols: 6,
                    c_rows: 5,
                    c_cols: 6,
                    ..Default::default()
                }],
            },
        };
        assert_eq!(ContractionRoute::Gemm.word(), "gemm");
        assert_eq!(ContractionRoute::Direct.word(), "direct");
        for route in [ContractionRoute::Gemm, ContractionRoute::Direct] {
            let answer = KernelAnswer {
                units: vec![UnitAnswer {
                    own_form: None,
                    texts: vec![],
                    meta: UnitMeta::default(),
                    defines: vec![],
                    contraction: Some(contraction(route)),
                    description: None,
                }],
                meta_source: String::new(),
                working_set_bytes: 0,
                wide_class: None,
                steps_reverse: Default::default(),
                dispatch_costs: None,
                peer: None,
                build: BuildAsk::default(),
                machine: None,
                builds: vec![],
            };
            assert_eq!(KernelAnswer::from_json(&answer.to_json()).unwrap(), answer);
        }
    }

    #[test]
    fn a_negative_slot_position_in_an_answer_is_refused_by_name() {
        let facts = Facts {
            row_planes: vec![RowPlane {
                cell: "c".into(),
                slot: 3,
            }],
            ..Facts::default()
        };
        let text = written_facts(&facts)
            .to_text()
            .replace("\"slot\":3", "\"slot\":-3");
        let parsed = Contract::parse(&text).unwrap();
        let why = read_written_facts(&parsed.0, String::new()).unwrap_err();
        assert!(why.reason.contains("slot"), "{}", why.reason);
    }

    #[test]
    fn derived_kernels_round_trip_and_two_of_one_name_and_role_are_refused() {
        use super::super::derived::DerivedFacts;
        use super::super::links::LinkFact;
        use super::super::unit_meta::{DerivedRole, LinkForm, LinkWhat};
        let kernel = |role| DerivedKernel {
            request: KernelRequest {
                body: Body::Plain(Member {
                    name: "k".into(),
                    sinks: vec![4],
                    declared: vec![],
                    force: None,
                    exempt: vec![],
                }),
                steps: Some(Steps::Fixed(3)),
                ..request()
            },
            role,
            facts: DerivedFacts {
                links: vec![LinkFact {
                    slot: "bar_x".into(),
                    what: LinkWhat::PrimalSlot,
                    form: LinkForm::Grad,
                    of: Some("x".into()),
                    reduced: true,
                }],
                ..DerivedFacts::default()
            },
        };
        let mut set = request();
        set.derived = vec![kernel(DerivedRole::Tape), kernel(DerivedRole::StepVjp)];
        assert_eq!(KernelRequest::from_json(&set.to_json()), Ok(set.clone()));
        set.derived.push(kernel(DerivedRole::Tape));
        let why = KernelRequest::from_json(&set.to_json()).unwrap_err();
        assert!(
            why.reason.contains("named k with the role Tape"),
            "{}",
            why.reason
        );
    }

    #[test]
    fn the_reserved_names_are_the_machine_answers_and_a_request_that_disagrees_is_refused_by_name()
    {
        let mut set = request();
        let answer = |text: &str| Some(Contract::parse(text).unwrap().0);
        set.machine = answer(r#"{"stated":{"reserved_names":["eg_run","eg_step"]}}"#);
        let read = KernelRequest::from_json(&set.to_json()).unwrap();
        assert_eq!(read.reserved_names, ["eg_run", "eg_step"]);
        set.reserved_names = vec!["eg_run".into(), "eg_step".into()];
        assert_eq!(KernelRequest::from_json(&set.to_json()), Ok(set.clone()));
        set.reserved_names = vec!["eg_run".into(), "mine".into()];
        let why = KernelRequest::from_json(&set.to_json()).unwrap_err().reason;
        assert!(
            why.contains("reserved_names") && why.contains("mine"),
            "{why}"
        );
        // a machine that states none leaves the request's own
        set.machine = answer(r#"{"stated":{}}"#);
        assert_eq!(KernelRequest::from_json(&set.to_json()), Ok(set.clone()));
        set.machine = Some(Json::Str("not an answer".into()));
        let why = KernelRequest::from_json(&set.to_json()).unwrap_err().reason;
        assert!(why.contains("machine"), "{why}");
    }

    #[test]
    fn a_jump_record_round_trips_and_one_that_is_no_object_or_states_a_member_twice_is_refused() {
        let mut set = request();
        set.derivative = Some(DerivativeTag {
            kind: "Vjp".into(),
            wrt: vec!["t".into()],
            primal: "p".into(),
            primal_unit: None,
            jump: Some(Json::Obj(vec![("rule".into(), Json::Str("spread".into()))])),
            steps_reverse: None,
        });
        let text = set.to_json();
        assert_eq!(KernelRequest::from_json(&text), Ok(set.clone()));
        let stated = "\"jump\":{\"rule\":\"spread\"}";
        for bad in ["\"jump\":[]", "\"jump\":3", "\"jump\":{\"h\":1,\"h\":2}"] {
            let hostile = text.replace(stated, bad);
            assert_ne!(hostile, text);
            let why = KernelRequest::from_json(&hostile).unwrap_err().reason;
            assert!(why.contains("jump"), "{bad}: {why}");
        }
    }

    #[test]
    fn a_derived_kernel_keeps_its_own_events_and_derivative_tag_and_never_the_kernels() {
        use super::super::derived::Events;
        use super::super::unit_meta::DerivedRole;
        let tag = |primal: &str| DerivativeTag {
            kind: "Vjp".into(),
            wrt: vec!["x".into()],
            primal: primal.into(),
            primal_unit: None,
            jump: None,
            steps_reverse: None,
        };
        let mut kernel = DerivedKernel {
            request: KernelRequest {
                name: "k_vjp".into(),
                body: Body::Plain(Member {
                    name: "k_vjp".into(),
                    sinks: vec![4],
                    declared: vec![],
                    force: None,
                    exempt: vec![],
                }),
                ..request()
            },
            role: DerivedRole::RefineVjp,
            facts: super::super::derived::DerivedFacts::default(),
        };
        kernel.facts.events = Events::Refine;
        kernel.request.derivative = Some(tag("k"));
        let mut set = request();
        set.derivative = Some(tag("k_source"));
        set.derived = vec![kernel.clone()];
        assert_eq!(KernelRequest::from_json(&set.to_json()), Ok(set.clone()));
        // an entry that states no tag has none, whatever the kernel's
        set.derived[0].request.derivative = None;
        let read = KernelRequest::from_json(&set.to_json()).unwrap();
        assert_eq!(read.derived[0].request.derivative, None);
        let hostile = set
            .to_json()
            .replace("\"events\":\"Refine\"", "\"events\":\"Later\"");
        assert_ne!(hostile, set.to_json());
        let why = KernelRequest::from_json(&hostile).unwrap_err().reason;
        assert!(why.contains("events") && why.contains("Later"), "{why}");
    }

    #[test]
    fn two_members_of_one_name_are_refused_by_name() {
        let member = |name: &str| Member {
            name: name.into(),
            sinks: vec![3],
            declared: vec![],
            force: None,
            exempt: vec![],
        };
        let mut chain = request();
        chain.body = Body::Chain(vec![member("a"), member("b")]);
        assert!(KernelRequest::from_json(&chain.to_json()).is_ok());
        chain.body = Body::Chain(vec![member("a"), member("b"), member("a")]);
        let why = KernelRequest::from_json(&chain.to_json()).unwrap_err();
        assert_eq!(why.kind, aether_contract::refuse::RefusalKind::BadRequest);
        assert!(why.reason.contains("named a"), "{}", why.reason);
    }

    #[test]
    fn a_request_that_states_the_retired_targets_or_facts_members_is_refused_by_name() {
        let good = request().to_json();
        for (retired, member) in [
            ("targets", r#""targets":["Host"],"#),
            ("facts", r#""facts":{"Host":"{}"},"#),
        ] {
            let text = good.replacen('{', &format!("{{{member}"), 1);
            assert_eq!(
                KernelRequest::from_json(&text),
                Err(unknown(format!("request key {retired}")))
            );
        }
    }

    #[test]
    fn the_target_and_companions_are_read_as_ids_and_the_machine_as_an_answer_object() {
        let mut both = request();
        both.machine = Some(
            Contract::parse(r#"{"key":"k1","stated":{},"tools_absent":[]}"#)
                .unwrap()
                .0,
        );
        both.companions = vec!["host_two".into(), "other".into()];
        let record = writer_record(&crate::testing::TestHost);
        both.writers = vec![
            ("host_two".into(), record.clone()),
            ("other".into(), record),
        ];
        let read = KernelRequest::from_json(&both.to_json()).unwrap();
        assert_eq!(
            (read.target.as_str(), &read.companions),
            ("host", &both.companions)
        );
        assert_eq!(read.machine, both.machine);
        let mut text_machine = both.clone();
        text_machine.machine = Some(Json::Str(r#"{"key":"k1"}"#.into()));
        let why = KernelRequest::from_json(&text_machine.to_json())
            .unwrap_err()
            .reason;
        assert!(why.contains("request key machine"), "{why}");
        both.companions = vec!["other".into(), "other".into()];
        let why = KernelRequest::from_json(&both.to_json())
            .unwrap_err()
            .reason;
        assert!(why.contains("the target other is named twice"), "{why}");
    }

    /// The facts answer that states the writer of the test backend `backend`, as its wing answers it, and nothing else.
    fn writer_facts(backend: &impl crate::backend::Backend) -> String {
        let record = backend.writer().facts().unwrap();
        Json::Obj(vec![("writer".into(), record)]).to_text()
    }

    use crate::testing::writer_record;

    /// A request for `target` whose own writer is `own`'s, with the companions `others` and their writer records.
    fn build_of(
        own: &impl crate::backend::Backend,
        target: &str,
        others: &[(&str, Json)],
    ) -> KernelRequest {
        let mut asked = request();
        asked.target = target.into();
        asked.companions = others.iter().map(|(id, _)| (*id).to_string()).collect();
        asked.writers = others
            .iter()
            .map(|(id, record)| ((*id).to_string(), record.clone()))
            .collect();
        let mut read = KernelRequest::from_json(&asked.to_json()).unwrap();
        read.facts = writer_facts(own);
        read
    }

    /// Oracle: writer-door 3.6, `any(sample_per_thread)`, `all(writes_banded)`, `all(writes_warp_form)` over the build's writers,
    /// each companion's as its own record states it.
    #[test]
    fn the_build_values_are_formed_from_the_own_writer_and_each_companions_record() {
        use crate::testing::{TestDevice, TestHost};
        let (host, device) = (writer_record(&TestHost), writer_record(&TestDevice));
        let values = |w: BuildWriters| {
            (
                w.any_sample_per_thread,
                w.own_banded,
                w.all_warp_form,
                w.own_warp_form,
            )
        };
        let formed = |own: &dyn Fn() -> KernelRequest| values(own().build_writers().unwrap());
        // a device with a host companion: the host writes neither the banded mode nor the warp form
        let device_and_host = || build_of(&TestDevice, "accel", &[("host", host.clone())]);
        assert_eq!(formed(&device_and_host), (true, true, false, true));
        // two device writers: both write the banded mode and the warp form
        let two_devices = || build_of(&TestDevice, "accel", &[("accel2", device.clone())]);
        assert_eq!(formed(&two_devices), (true, true, true, true));
        // two host writers: neither writes one sample per thread
        let two_hosts = || build_of(&TestHost, "host", &[("host2", host.clone())]);
        assert_eq!(formed(&two_hosts), (false, false, false, false));
        let device_alone = || build_of(&TestDevice, "accel", &[]);
        assert_eq!(formed(&device_alone), (true, true, true, true));
    }

    #[test]
    fn a_companion_without_a_writer_record_and_a_record_of_no_companion_are_refused_by_name() {
        let record = writer_record(&crate::testing::TestHost);
        let mut asked = request();
        asked.companions = vec!["accel".into()];
        let why = KernelRequest::from_json(&asked.to_json())
            .unwrap_err()
            .reason;
        assert_eq!(
            why,
            "request key writers: the companion accel states no writer record"
        );
        asked.writers = vec![
            ("accel".into(), record.clone()),
            ("tpu".into(), record.clone()),
        ];
        let why = KernelRequest::from_json(&asked.to_json())
            .unwrap_err()
            .reason;
        assert_eq!(
            why,
            "request key writers: tpu is no companion or leader of the request"
        );
        asked.writers = vec![("accel".into(), Json::Str("{}".into()))];
        let why = KernelRequest::from_json(&asked.to_json())
            .unwrap_err()
            .reason;
        assert!(why.contains("request key writers"), "{why}");
        asked.writers = vec![("accel".into(), record)];
        let read = KernelRequest::from_json(&asked.to_json()).unwrap();
        assert_eq!(read.writers, asked.writers);
    }

    #[test]
    fn a_request_lowered_without_its_facts_answer_is_refused_naming_its_target() {
        let why = request().own_facts().unwrap_err().reason;
        assert_eq!(why, "no facts answer for the target host");
    }

    #[test]
    fn a_request_round_trips() {
        let one = request();
        assert_eq!(KernelRequest::from_json(&one.to_json()), Ok(one));
    }

    #[test]
    fn an_unknown_key_member_or_version_is_refused_by_name() {
        let good = request().to_json();
        let extra = good.replacen('{', "{\"surprise\":1,", 1);
        assert_eq!(
            KernelRequest::from_json(&extra),
            Err(unknown("request key surprise"))
        );
        let member = good.replacen("\"Float64\"", "\"Float16\"", 1);
        assert_eq!(
            KernelRequest::from_json(&member),
            Err(unknown("member Float16 of scalar"))
        );
        let missing = good.replacen("\"name\":\"k\",\"scalar\"", "\"scalar\"", 1);
        assert_eq!(
            KernelRequest::from_json(&missing),
            Err(unknown("request key name missing in request"))
        );
        // the version member of the earlier schema is no member now
        let version = good.replacen('{', "{\"v\":1,", 1);
        assert_eq!(
            KernelRequest::from_json(&version),
            Err(unknown("request key v"))
        );
    }

    /// The request with its `relations` member replaced by the JSON text `rows`.
    fn with_relations(rows: &str) -> Result<KernelRequest, Refusal> {
        let good = request().to_json();
        KernelRequest::from_json(&format!(
            "{},\"relations\":{rows}}}",
            good.strip_suffix('}').unwrap_or(&good)
        ))
    }

    #[test]
    fn relations_round_trip_and_each_hostile_row_is_refused_by_name() {
        let row = |plane: &str, of: &str, kind: &str| {
            format!(r#"{{"plane":"{plane}","of":"{of}","kind":"{kind}"}}"#)
        };
        let mut one = request();
        one.relations = RELATION_KINDS
            .iter()
            .enumerate()
            .map(|(at, (kind, _))| Relation {
                plane: format!("d{at}"),
                of: "x".into(),
                kind: *kind,
            })
            .collect();
        assert_eq!(KernelRequest::from_json(&one.to_json()), Ok(one));
        let refused = |rows: String| with_relations(&rows).unwrap_err().reason;
        assert!(refused("7".into()).contains("relations: not a list"));
        assert_eq!(
            with_relations("null").unwrap().relations,
            vec![],
            "null states none"
        );
        assert!(refused("[null]".into()).contains("relations"));
        assert!(refused(format!("[{}]", row("g", "x", "sideways"))).contains("sideways"));
        assert!(refused(format!("[{}]", row("g", "g", "gradient"))).contains("derived from itself"));
        let twice = format!(
            "[{},{}]",
            row("g", "x", "gradient"),
            row("g", "y", "tangent")
        );
        assert!(refused(twice).contains("derived twice"));
        let missing = r#"[{"plane":"g","kind":"gradient"}]"#;
        assert!(refused(missing.into()).contains("of"));
        let unknown_member = r#"[{"plane":"g","of":"x","kind":"gradient","extra":1}]"#;
        assert!(refused(unknown_member.into()).contains("extra"));
        assert_eq!(with_relations("[]").unwrap().relations, vec![]);
    }
}
