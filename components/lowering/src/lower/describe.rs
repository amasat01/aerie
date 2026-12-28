//! The description of a unit: what a binder reads of it before anything is built, filled from the unit's typed meta, the
//! request and the answer of the kernel. Every member comes from a stated fact of the meta, of the request or of the IR's own
//! constants, never from a plane's name.
use super::active::is_fault_cells;
use super::derived::Events;
use super::request::{declared_slots, DeclaredSlot, KernelRequest, RelationKind, UnitAnswer};
use super::unit_meta::{
    Access, BranchCost, DerivedRole, Dispatch, DispatchStrategy, FactValue, Keyed, PlaneLayout,
    PlaneUnit, Precision, ReduceOp, Slot, SlotRole, Stage, TargetRecord, Team, TeamGrid, UnitMeta,
    WideLayout, Wire, WireDtype, FINISH_ENTRY_COUNTS, SLOT_GATHER, SLOT_PARAM_PLANE, SLOT_PRIOR,
    SLOT_ZEROED,
};
use aerie_record::description::{Description, TargetEntry};
use aether_contract::json::Json;
use codec::json::{parse, J};
use raptor_wings::held::HeldFrame;
use raptor_wings::segment::{class_name, stale_name};
use std::borrow::Cow;

/// What the units of one answer share: every unit's meta (a cut kernel's listing unit and a segmented group's units are among
/// them) and the contractions they are.
struct Family<'a> {
    /// The meta of every unit of the answer.
    metas: Vec<&'a UnitMeta>,
    /// What the held plan put in the local arrays of each unit's body, in the order of `metas`: for the description alone, so the
    /// description of a unit and the one a cut kernel nests for its stage state the same.
    locals: Vec<HeldFrame>,
    /// The bytes of scratch each host thread holds for each unit's body, as its host text's writer states them, in the order of
    /// `metas`; none for a unit with no host text.
    scratch: Vec<Option<i64>>,
    /// `{"unit", ...}` of each unit that is a dense contraction, with the record the library states of it.
    contractions: Vec<J>,
    /// The name of the unit a runtime loads for the kernel and the derived kernels it states; none when it has none.
    derived: Option<(String, Vec<J>)>,
}

impl Family<'_> {
    /// What the held plan put in the local arrays of the unit named `name`, none when the answer has no such unit.
    fn local_of(&self, name: &str) -> HeldFrame {
        self.metas
            .iter()
            .zip(&self.locals)
            .find(|(meta, _)| meta.name == name)
            .map_or_else(HeldFrame::default, |(_, local)| *local)
    }

    /// The bytes of scratch each host thread holds for the unit named `name`, none when it has no host text.
    fn scratch_of(&self, name: &str) -> Option<i64> {
        self.metas
            .iter()
            .zip(&self.scratch)
            .find(|(meta, _)| meta.name == name)
            .and_then(|(_, bytes)| *bytes)
    }
}

/// Fills the description of every unit of `units` from its meta and the request. The backend that loads the unit and the costs
/// its dispatches are priced with are the build's and are not known here: the merge states them.
pub fn fill(request: &KernelRequest, units: &mut [UnitAnswer]) {
    let kernels = kernel_ranges(units);
    let derived = derived_records(request, units, &kernels[1..]);
    let family = Family {
        derived: loaded_unit(units, &kernels[0])
            .filter(|_| !derived.is_empty())
            .map(|at| (units[at].meta.name.clone(), derived)),
        metas: units.iter().map(|u| &u.meta).collect(),
        locals: units.iter().map(|u| u.local).collect(),
        scratch: units
            .iter()
            .map(|u| u.texts.iter().find_map(|t| t.facts.host_scratch_bytes))
            .collect(),
        contractions: units
            .iter()
            .filter_map(|u| {
                let found = u.contraction.as_ref()?;
                let mut members = vec![("unit".into(), text(&u.meta.name))];
                if let J::Obj(own) = value_of(&found.put()) {
                    members.extend(own.into_owned());
                }
                Some(J::Obj(members.into()))
            })
            .collect(),
    };
    // a derived kernel's units are described by its own request: its derivative tag and members, never the kernel's
    let requests = std::iter::once(request).chain(request.derived.iter().map(|k| &k.request));
    let described: Vec<Description> = kernels
        .iter()
        .zip(requests)
        .flat_map(|(range, own)| range.clone().map(move |at| (at, own)))
        .map(|(at, own)| {
            let mut described = describe(&units[at].meta, own, &family, true);
            states_launch(&mut described, &units[at]);
            described
        })
        .collect();
    for (unit, description) in units.iter_mut().zip(described) {
        unit.description = Some(description.to_json());
    }
}

/// The launch of the unit on the target of its library: the threads of a block and the team of a form only that library writes.
/// The cut the targets share holds neither.
fn states_launch(description: &mut Description, unit: &UnitAnswer) {
    for (_, entry) in &mut description.targets {
        if unit.meta.launch.block > 0 {
            entry.block = number(unit.meta.launch.block);
        }
        if let Some(form) = &unit.own_form {
            entry.team = object(
                [
                    ("threads", form.block),
                    ("lanes", form.lanes),
                    ("warps", form.warps),
                ]
                .into_iter()
                .map(|(name, value)| (name.to_string(), number(value))),
            );
        }
    }
}

/// The units of each kernel of the answer, in order: the request's kernel's, then each derived kernel's, from the unit that
/// carries its derived record up to the next such unit.
fn kernel_ranges(units: &[UnitAnswer]) -> Vec<std::ops::Range<usize>> {
    let mut starts: Vec<usize> = (1..units.len())
        .filter(|&at| units[at].meta.derived.is_some())
        .collect();
    starts.insert(0, 0);
    let ends = starts.iter().skip(1).copied().chain([units.len()]);
    starts.iter().zip(ends).map(|(&s, e)| s..e).collect()
}

/// The unit a runtime loads for the kernel of the units `range`: its first unit with a text (the unit that lists a cut kernel's
/// stages has none, and its first stage carries the listing).
fn loaded_unit(units: &[UnitAnswer], range: &std::ops::Range<usize>) -> Option<usize> {
    range.clone().find(|&at| !units[at].texts.is_empty())
}

/// `{"role", "kernel", "digest"}` of each derived kernel of the request, whose units are `ranges` in order: its role and the name
/// and digest of the unit a runtime loads for it. A taping twin states the steps it keeps (its tape's rows over the rows of one
/// step, which the lowering checked divide), and a unit of a refined run says so.
fn derived_records(
    request: &KernelRequest,
    units: &[UnitAnswer],
    ranges: &[std::ops::Range<usize>],
) -> Vec<J> {
    let mut records = vec![];
    for (kernel, range) in request.derived.iter().zip(ranges) {
        let carrier = &units[range.start].meta;
        let Some(derived) = &carrier.derived else {
            continue; // a range after the first starts at a unit with a derived record
        };
        let loaded = &units[loaded_unit(units, range).unwrap_or(range.start)].meta;
        let mut record = vec![
            ("role".into(), text(derived_role_word(derived.role))),
            ("kernel".into(), text(&loaded.name)),
            ("digest".into(), text(&loaded.digest)),
        ];
        if let Some(tape) = derived.tape_slot.and_then(|s| carrier.body.slots.get(s)) {
            let rows: i64 = tape.shape.iter().product();
            record.push(("window".into(), number(rows / derived.tape_rows)));
        }
        if kernel.facts.events == Events::Refine {
            record.push(("events".into(), text("refine")));
        }
        records.push(J::Obj(record.into()));
    }
    records
}

/// The description of the unit `meta` of the kernel `request` states, one of the units of `family`. The first stage of a cut
/// kernel lists the stages when `lists_stages`; a stage's own description (the one a listing carries) does not.
fn describe(
    meta: &UnitMeta,
    request: &KernelRequest,
    family: &Family,
    lists_stages: bool,
) -> Description {
    let slots = &meta.body.slots;
    // the unit that lists the stages this unit is one of, and this unit's place among them
    let listing = family.metas.iter().copied().find_map(|source| {
        let at = source
            .stages
            .iter()
            .position(|st| st.unit.name == meta.name)?;
        Some((source, at))
    });
    // the fault cells of a checked unit are the door's own: no table a caller binds from states them; nor are the slots of the
    // held planes, which the door makes and binds in the plan of the target that holds the values
    let held = held_slots(meta, family, listing);
    let bindable = bindable_slots(slots, request, &held);
    let scalar = scalar_word(meta.precision);
    let segmented = meta
        .body
        .dispatches
        .iter()
        .any(|d| d.strategy == DispatchStrategy::Segmented);
    // a team stage after the first, and a unit of a segmented split, declare none of the kernel's planes
    let owns_planes = !segmented
        && !listing.is_some_and(|(source, at)| at > 0 && source.stages[at].team.is_some());
    let declared = if owns_planes {
        declared_slots(request)
    } else {
        vec![]
    };
    let mut kept: Vec<(Cow<'static, str>, J)> = vec![
        ("kernel".into(), text(&meta.name)),
        ("precision".into(), text(scalar)),
        ("exec_access".into(), text(access_word(meta.body.access))),
        ("digest".into(), text(&meta.digest)),
        (
            "params".into(),
            J::Arr(slots_of(slots, SlotRole::Uniform).map(param).collect()),
        ),
        ("dispatch".into(), dispatches(meta)),
        ("planes_written".into(), {
            let mut written: Vec<&str> = slots
                .iter()
                .filter(|s| s.written)
                .map(|s| s.name.as_str())
                .collect();
            written.sort_unstable();
            written.dedup();
            J::Arr(written.into_iter().map(text).collect())
        }),
        ("buffers".into(), J::Arr(vec![].into())),
        ("terminated_readonly".into(), J::Bool(meta.finish.is_none())),
    ];
    kept.extend(finish_record(meta).map(|record| ("finish".into(), record)));
    kept.extend(slot_tables(&bindable, scalar));
    let first_of = listing.filter(|(source, at)| *at == 0 && source.name != meta.name);
    optional_members(meta, request, first_of.map(|(source, _)| source), &mut kept);
    body_members(meta, request, &mut kept);
    if owns_planes {
        declared_members(meta, request, &declared, &mut kept);
    }
    kept.extend(classify_index_planes(meta));
    kept.extend(door_made(slots, request));
    kept.extend(text_members(&held, family, &meta.name));
    if let Some(tag) = &request.derivative {
        kept.push(("derivative".into(), value_of(&tag.write())));
    }
    if !request.lanes.is_empty() {
        let lanes = request.lanes.iter().map(|lane| value_of(&lane.write()));
        kept.push(("lanes".into(), J::Arr(lanes.collect())));
    }
    kept.push(("launch".into(), launch(meta)));
    let axes = plane_axes(meta, first_of.map(|(source, _)| source), &declared);
    if !axes.is_empty() {
        kept.push(("plane_axes".into(), J::Obj(axes.into())));
    }
    refine_members(request, &mut kept);
    if !family.contractions.is_empty() {
        let contractions = family.contractions.clone();
        kept.push(("contractions".into(), J::Arr(contractions.into())));
    }
    if let Some((source, 0)) = listing {
        first_stage_members(source, request, family, lists_stages, &mut kept);
    }
    if meta.body.cell_row > 0 {
        kept.push(("cell_row".into(), number(meta.body.cell_row)));
    }
    kernel_wide_members(meta, family, &mut kept);
    kept.push((
        "slots".into(),
        J::Arr(bindable.iter().map(|s| text(&s.name)).collect()),
    ));
    let planes = bound_planes(&bindable);
    Description {
        kept,
        address_bytes: meta.address_bytes,
        reads_first: request.reads_first.clone(),
        planes,
        loads: String::new(),
        targets: meta
            .targets
            .iter()
            .map(|r| (r.key.clone(), target_entry(r)))
            .collect(),
    }
}

/// Every plane name the unit binds (its slots but the uniforms, extents and sample count), sorted, each once.
fn bound_planes(slots: &[Slot]) -> Vec<String> {
    let mut planes: Vec<String> = slots
        .iter()
        .filter(|s| {
            !matches!(
                s.role,
                SlotRole::Uniform | SlotRole::Extent | SlotRole::Nsamples
            )
        })
        .map(|s| s.name.clone())
        .collect();
    planes.sort();
    planes.dedup();
    planes
}

/// The output planes with stated axes: those `listing` (the unit that lists the stages, for a first stage) states, then the
/// unit's own, which replace a statement of the same plane.
fn plane_axes(
    meta: &UnitMeta,
    listing: Option<&UnitMeta>,
    declared: &[&DeclaredSlot],
) -> Vec<(Cow<'static, str>, J)> {
    let mut axes = listing.map_or(vec![], |source| stated_plane_axes(source, declared));
    for (name, value) in stated_plane_axes(meta, declared) {
        axes.retain(|(held, _)| *held != name);
        axes.push((name, value));
    }
    axes
}

/// The per-slot tables of a unit: its mutable and output records, the per-sample widths, the shapes (`null` for a plane of a
/// run-time length), the wire dtypes and the static shapes of its slots, its wide inputs, plane outputs and zeroed outputs, and
/// its slots as `[role, name]` pairs with the mirror of each.
fn slot_tables(slots: &[Slot], scalar: &'static str) -> Vec<(Cow<'static, str>, J)> {
    vec![
        (
            "mutables".into(),
            J::Arr(
                slots
                    .iter()
                    .filter(|s| matches!(s.role, SlotRole::Mutable | SlotRole::Out))
                    .map(mutable)
                    .collect(),
            ),
        ),
        (
            "arg_widths".into(),
            object(
                slots
                    .iter()
                    .filter(|s| sample_shaped(s.role))
                    .map(|s| (s.name.clone(), number(width(s)))),
            ),
        ),
        (
            "arg_shapes".into(),
            object(slots.iter().filter_map(|s| {
                if sample_shaped(s.role) {
                    Some((s.name.clone(), number(width(s))))
                } else if runtime_length(s.role) {
                    Some((s.name.clone(), J::Null))
                } else {
                    None
                }
            })),
        ),
        (
            "arg_dtypes".into(),
            object(
                slots
                    .iter()
                    .map(|s| (s.name.clone(), text(wire_word(s.dtype, scalar)))),
            ),
        ),
        (
            "slot_shapes".into(),
            object(slots.iter().map(|s| {
                (
                    s.name.clone(),
                    J::Arr(s.shape.iter().map(|e| number(*e)).collect()),
                )
            })),
        ),
        (
            "wide_inputs".into(),
            names(slots_of(slots, SlotRole::WideIn)),
        ),
        (
            "plane_outputs".into(),
            names(slots_of(slots, SlotRole::PlaneOut)),
        ),
        (
            "zeroed_outputs".into(),
            names(slots_of(slots, SlotRole::PlaneOut).filter(|s| s.flags & SLOT_ZEROED != 0)),
        ),
        (
            "arg_spec".into(),
            J::Arr(
                slots
                    .iter()
                    .map(|s| J::Arr(vec![text(role_word(s.role)), text(&s.name)].into()))
                    .collect(),
            ),
        ),
        (
            "arg_mirrors".into(),
            object(slots.iter().map(|s| (s.name.clone(), text(&s.mirror)))),
        ),
    ]
}

/// The members a unit states only when it has something to state: the relations of its planes (a cut kernel's first stage
/// states the gradients of the outputs a later stage writes, read from `listing`, the unit that lists the stages), the
/// companions, counts and winners of its body, its cells and its parameter planes.
fn optional_members(
    meta: &UnitMeta,
    request: &KernelRequest,
    listing: Option<&UnitMeta>,
    kept: &mut Vec<(Cow<'static, str>, J)>,
) {
    let slots = &meta.body.slots;
    let name_of = |slot: usize| slots.get(slot).map_or(J::Null, |s| text(&s.name));
    let mut when = |name: &'static str, member: J| {
        if !matches!(&member, J::Arr(a) if a.is_empty())
            && !matches!(&member, J::Obj(o) if o.is_empty())
        {
            kept.push((name.into(), member));
        }
    };
    let own = |plane: &str| slots.iter().any(|s| s.name == plane);
    let listed =
        |plane: &str| listing.is_some_and(|l| l.body.slots.iter().any(|s| s.name == plane));
    // every gradient is stated under `gradient_of`, the ones accumulated at a looked-up plane's indices included
    for (member, kinds) in [
        (
            "gradient_of",
            &[RelationKind::Gradient, RelationKind::AdjointLike][..],
        ),
        ("tangent_of", &[RelationKind::Tangent]),
        ("cotangent_of", &[RelationKind::Cotangent]),
        ("next_of", &[RelationKind::Next]),
        ("adjoint_like", &[RelationKind::AdjointLike]),
    ] {
        // a next value the unit does not bind is kept when a cotangent the unit binds arrives at it
        let arrived_at = |plane: &str| {
            request
                .relations
                .iter()
                .any(|r| r.kind == RelationKind::Cotangent && r.of == plane && own(&r.plane))
        };
        let related = request
            .relations
            .iter()
            .filter(|r| kinds.contains(&r.kind))
            .filter(|r| {
                own(&r.plane)
                    || (member == "gradient_of" && listed(&r.plane))
                    || (r.kind == RelationKind::Next && arrived_at(&r.plane))
            })
            .map(|r| (r.plane.clone(), text(&r.of)));
        when(member, object(related));
    }
    let pairs = |list: Vec<(usize, usize)>| {
        object(
            list.into_iter()
                .map(|(a, b)| (key_of(&name_of(a)), name_of(b))),
        )
    };
    when(
        "companions",
        pairs(
            meta.body
                .companions
                .iter()
                .map(|c| (c.slot, c.target_slot))
                .collect(),
        ),
    );
    when(
        "counts",
        pairs(
            meta.body
                .counts
                .iter()
                .map(|c| (c.slot, c.of_slot))
                .collect(),
        ),
    );
    when(
        "winners",
        pairs(
            meta.body
                .winners
                .iter()
                .map(|w| (w.slot, w.of_slot))
                .collect(),
        ),
    );
    when(
        "cells",
        object(meta.body.cells.iter().map(|c| {
            (
                c.name.clone(),
                cell_record(c.op, c.position, c.columns, None),
            )
        })),
    );
    when(
        "param_planes",
        names(slots.iter().filter(|s| s.flags & SLOT_PARAM_PLANE != 0)),
    );
}

/// The members of a unit's body a binder reads besides its slot tables: its reserved planes, the planes stored once for the
/// run, its gathered matrices and the kernel's broadcast pattern, its finish and the planes whose names join a group to a wire
/// The finish record of a unit that finishes samples: its mask, its counter and its step count (a fixed count, or `"auto"` with
/// its cap).
fn finish_record(meta: &UnitMeta) -> Option<J> {
    let finish = meta.finish.as_ref()?;
    let slots = &meta.body.slots;
    let name_of = |slot: usize| slots.get(slot).map_or(J::Null, |s| text(&s.name));
    let mut record = vec![
        ("mask".into(), name_of(finish.mask_slot)),
        ("counter".into(), name_of(finish.counter_slot)),
    ];
    match finish.steps_max {
        Some(most) => {
            record.push(("steps".into(), text("auto")));
            record.push(("steps_max".into(), number(most)));
        }
        None => record.push(("steps".into(), number(finish.steps))),
    }
    Some(J::Obj(record.into()))
}

/// name.
fn body_members(meta: &UnitMeta, request: &KernelRequest, kept: &mut Vec<(Cow<'static, str>, J)>) {
    let slots = &meta.body.slots;
    let own = |plane: &str| slots.iter().any(|s| s.name == plane);
    let reserved = |role: SlotRole, name: &str| {
        slots
            .iter()
            .any(|s| s.role == role && s.name == name)
            .then(|| text(name))
    };
    if let Some(plane) = reserved(SlotRole::Lookup, super::segment::FUSED_STEPS_PLANE) {
        kept.push(("steps_plane".into(), plane));
    }
    if let Some(plane) = ir_text("CELL_PLANE").and_then(|cell| reserved(SlotRole::PlaneIn, &cell)) {
        kept.push(("cell_plane".into(), plane));
    }
    let mut when = |name: &'static str, member: J| {
        if !matches!(&member, J::Arr(a) if a.is_empty())
            && !matches!(&member, J::Obj(o) if o.is_empty())
        {
            kept.push((name.into(), member));
        }
    };
    when(
        "run_stores",
        J::Arr(
            request
                .run_stores
                .iter()
                .filter(|plane| own(plane))
                .map(|plane| text(plane))
                .collect(),
        ),
    );
    when(
        "gather_mats",
        object(
            slots
                .iter()
                .filter(|s| s.flags & SLOT_GATHER != 0)
                .map(|s| {
                    (
                        s.name.clone(),
                        s.gather.as_ref().map_or(J::Null, |p| flags(p)),
                    )
                }),
        ),
    );
    when(
        "broadcast",
        object(
            request
                .broadcast
                .iter()
                .map(|(plane, pattern)| (plane.clone(), flags(pattern))),
        ),
    );
    if let Some(finish) = &meta.finish {
        for (member, count) in [
            ("step_ops", finish.step_ops),
            ("fp64_ops_ir", finish.fp64_ops_ir),
        ] {
            if let Some(count) = count.filter(|c| *c >= 0) {
                kept.push((member.into(), number(count)));
            }
        }
        if finish.flags & FINISH_ENTRY_COUNTS != 0 {
            kept.push(("entry_counts_finished".into(), J::Bool(true)));
        }
    }
    if let Some(separator) = ir_text("NAMESPACE_SEP") {
        let joined = slots.iter().filter_map(|s| {
            let (group, wire) = s.name.rsplit_once(separator.as_str())?;
            Some((
                s.name.clone(),
                J::Obj(vec![("group".into(), text(group)), ("wire".into(), text(wire))].into()),
            ))
        });
        let joined = object(joined);
        if !matches!(&joined, J::Obj(o) if o.is_empty()) {
            kept.push(("plane_names".into(), joined));
        }
    }
}

/// The members a unit that declares the kernel's planes states from them (`declared`, the request's declared slots) and from its
/// own slots: its sorted and index inputs, the notes of its annotated planes, the grouped parameters, the natural shapes of the
/// shared parameters it binds and the declared planes it never binds.
fn declared_members(
    meta: &UnitMeta,
    request: &KernelRequest,
    declared: &[&DeclaredSlot],
    kept: &mut Vec<(Cow<'static, str>, J)>,
) {
    let slots = &meta.body.slots;
    let of = |name: &str| declared.iter().copied().find(|d| d.name == name);
    let bound = |name: &str| {
        slots.iter().any(|s| s.name == name) || meta.body.cells.iter().any(|c| c.name == name)
    };
    let mut when = |name: &'static str, member: J| {
        if !matches!(&member, J::Arr(a) if a.is_empty())
            && !matches!(&member, J::Obj(o) if o.is_empty())
        {
            kept.push((name.into(), member));
        }
    };
    when(
        "sorted_inputs",
        names(
            slots
                .iter()
                .filter(|s| of(&s.name).is_some_and(|d| d.facts.sorted)),
        ),
    );
    when(
        "index_planes",
        names(
            slots
                .iter()
                .filter(|s| of(&s.name).is_some_and(|d| d.tag.as_deref() == Some("index"))),
        ),
    );
    when(
        "plane_meta",
        object(slots.iter().filter_map(|s| {
            let notes = &of(&s.name)?.facts.notes;
            (!notes.is_empty()).then(|| {
                let notes = notes.iter().map(|(k, v)| (k.clone().into(), text(v)));
                (s.name.clone(), J::Obj(notes.collect()))
            })
        })),
    );
    for (member, form) in [("records", "Record"), ("rows", "Rows")] {
        let mut groups: Vec<(Cow<'static, str>, J)> = vec![];
        for (plane, group) in declared
            .iter()
            .filter_map(|d| Some((&d.name, d.facts.group.as_ref()?)))
            .filter(|(_, g)| g.form == form)
        {
            let field = (group.field.clone().into(), text(plane));
            match groups.iter_mut().find(|(p, _)| *p == group.parameter) {
                Some((_, J::Obj(fields))) => fields.to_mut().push(field),
                _ => groups.push((group.parameter.clone().into(), J::Obj(vec![field].into()))),
            }
        }
        when(member, J::Obj(groups.into()));
    }
    // a shared parameter's natural shape: the slot's own shape, then the extents of the axes of the plane the unit binds
    when(
        "param_shapes",
        object(request.shared.iter().filter_map(|n| {
            let at = slots.iter().position(|s| s.name == *n)?;
            let axes = meta.launch.plane_axes.iter().find(|a| a.slot == at);
            let extents = axes.map_or(&[][..], |a| a.extents.as_slice());
            let shape = slots[at].shape.iter().chain(extents);
            Some((n.clone(), J::Arr(shape.map(|e| number(*e)).collect())))
        })),
    );
    when(
        "unused_planes",
        J::Arr(
            request
                .planes
                .iter()
                .filter(|n| !bound(n))
                .map(|n| text(n))
                .collect(),
        ),
    );
}

/// The members a unit states from the whole kernel: the derived kernels when it is the unit a runtime loads, and the chunk cap of
/// the kernel's ordered scatters.
fn kernel_wide_members(meta: &UnitMeta, family: &Family, kept: &mut Vec<(Cow<'static, str>, J)>) {
    if let Some((_, records)) = family
        .derived
        .as_ref()
        .filter(|(loaded, _)| *loaded == meta.name)
    {
        kept.push(("derived".into(), J::Arr(records.clone().into())));
    }
    let chunk_cap = family.metas.iter().map(|m| m.body.scatter_chunks).max();
    if let Some(cap) = chunk_cap.filter(|cap| *cap > 0) {
        kept.push(("scatter_chunks".into(), number(cap)));
    }
}

/// The slots a caller binds: those of the unit but the door's own fault cells and the made slots of its held planes.
fn bindable_slots(slots: &[Slot], request: &KernelRequest, held: &[String]) -> Vec<Slot> {
    slots
        .iter()
        .filter(|s| !is_fault_cells(request, &s.name) && !held.contains(&s.name))
        .cloned()
        .collect()
}

/// The members that only the unit's own host text and held plan state: the made slots of its held planes, the values it keeps in
/// local arrays and the scratch each host thread holds for it.
fn text_members(held: &[String], family: &Family, name: &str) -> Vec<(Cow<'static, str>, J)> {
    let mut members: Vec<(Cow<'static, str>, J)> = held_member(held).into_iter().collect();
    members.extend(local_arrays_member(family.local_of(name)));
    members.extend(
        family
            .scratch_of(name)
            .map(|bytes| ("host_scratch_bytes".into(), number(bytes))),
    );
    members
}

/// The member that names the made slots of a unit's held planes, when it has some.
fn held_member(held: &[String]) -> Option<(Cow<'static, str>, J)> {
    (!held.is_empty()).then(|| {
        let names = held.iter().map(|name| text(name));
        ("held_slots".into(), J::Arr(names.collect()))
    })
}

/// The member that states the values a host unit keeps in the generated function's own local arrays and their bytes, when it keeps
/// some: the figures are the held plan's, summed over the unit's bodies. The writer may keep further copies of an array (a tile of
/// samples, a second path), so the bytes are what the plan placed, not the function's whole stack. The runtime is handed nothing of
/// them: they are no part of the unit's meta, and a device unit and a unit of the plain-C library never have them.
fn local_arrays_member(local: HeldFrame) -> Option<(Cow<'static, str>, J)> {
    (local.values > 0).then(|| {
        let figures = [
            ("values", i64::try_from(local.values).unwrap_or(i64::MAX)),
            ("bytes", local.bytes),
        ];
        let members: Vec<(Cow<'static, str>, J)> = figures
            .into_iter()
            .map(|(name, value)| (name.into(), number(value)))
            .collect();
        ("local_arrays".into(), J::Obj(members.into()))
    })
}

/// The names of the slots of `meta` that are the made slots of a held plane: a lookup slot of a unit no team runs that takes its
/// extents from no other plane, read through a plane some unit of the family records without a promised fill. The door makes each
/// such plane and binds the slot, so no caller binds it, and which of them a unit has is the plan of the target that lowered it.
fn held_slots(
    meta: &UnitMeta,
    family: &Family,
    listing: Option<(&UnitMeta, usize)>,
) -> Vec<String> {
    if listing.is_some_and(|(source, at)| source.stages[at].team.is_some()) {
        return vec![];
    }
    let planes = |name: &str| {
        family.metas.iter().any(|m| {
            m.body
                .team_planes
                .iter()
                .any(|p| p.name == name && !p.fill_promised)
        })
    };
    meta.body
        .slots
        .iter()
        .filter(|s| s.role == SlotRole::Lookup && s.like_slot.is_none() && planes(&s.name))
        .map(|s| s.name.clone())
        .collect()
}

/// The planes the unit's entry takes that the door makes and binds itself: no table a caller binds from states them.
fn door_made(slots: &[Slot], request: &KernelRequest) -> Option<(Cow<'static, str>, J)> {
    let made: Vec<J> = slots
        .iter()
        .filter(|s| is_fault_cells(request, &s.name))
        .map(|s| text(&s.name))
        .collect();
    (!made.is_empty()).then(|| ("door_made".into(), J::Arr(made.into())))
}

/// The `index_planes` of the unit that classifies a segmented group: the slots it binds that the group's selector reads (the
/// `selector_reads` its dispatch entries state), since the unit reads them to choose each sample's class.
fn classify_index_planes(meta: &UnitMeta) -> Option<(Cow<'static, str>, J)> {
    let own = meta
        .body
        .dispatches
        .iter()
        .find(|d| is_classify_record(d))?;
    let read = |slot: &&Slot| own.selector_reads.iter().any(|pair| pair[1] == slot.name);
    let planes = names(meta.body.slots.iter().filter(read));
    (!matches!(&planes, J::Arr(a) if a.is_empty())).then(|| ("index_planes".into(), planes))
}

/// The planes of the refine entry of a kernel that declares a time step, as the request names them: `refine_planes` =
/// `{"t0", "tau"}` and `time_planes` = `{"plane", "step"}`.
fn refine_members(request: &KernelRequest, kept: &mut Vec<(Cow<'static, str>, J)>) {
    let Some(named) = &request.refine else {
        return;
    };
    let pair = |a: &'static str, plane_a: &str, b: &'static str, plane_b: &str| {
        J::Obj(vec![(a.into(), text(plane_a)), (b.into(), text(plane_b))].into())
    };
    kept.push((
        "refine_planes".into(),
        pair("t0", &named.t0, "tau", &named.tau),
    ));
    kept.push((
        "time_planes".into(),
        pair("plane", &named.time, "step", &named.step),
    ));
}

/// `{name: {payload, axes}}` of the output planes `meta` states axes for: the plane's value components come first, then the
/// named axes. The components are the slot's own shape where the slot holds the value whole, and otherwise the leading stated
/// axes (one per dimension of the declared plane beyond the slot's; a plane declared with its whole type, the payload followed by
/// the extents of its leading axes, is read the same way). A plane whose stated axes are all payload is not listed;
/// a plane `declared` does not hold is listed whole.
fn stated_plane_axes(meta: &UnitMeta, declared: &[&DeclaredSlot]) -> Vec<(Cow<'static, str>, J)> {
    let mut out = vec![];
    for stated in &meta.launch.plane_axes {
        let Some(slot) = meta.body.slots.get(stated.slot) else {
            continue;
        };
        if !matches!(
            slot.role,
            SlotRole::Mutable | SlotRole::Out | SlotRole::PlaneOut
        ) {
            continue;
        }
        let axes: Vec<J> = stated
            .labels
            .iter()
            .zip(&stated.extents)
            .map(|(label, extent)| {
                J::Obj(
                    vec![
                        ("label".into(), label.as_deref().map_or(J::Null, text)),
                        ("extent".into(), extent_of(*extent)),
                    ]
                    .into(),
                )
            })
            .collect();
        let rank = declared
            .iter()
            .find(|d| d.name == slot.name)
            .map_or(0, |d| d.shape.len());
        let components = rank.saturating_sub(slot.shape.len());
        if axes.len() == components {
            continue;
        }
        let payload = stated.extents[..components.min(stated.extents.len())]
            .iter()
            .map(|e| extent_of(*e))
            .chain(slot.shape.iter().map(|e| number(*e)));
        out.retain(|(held, _): &(Cow<'static, str>, J)| *held != slot.name);
        out.push((
            slot.name.clone().into(),
            J::Obj(
                vec![
                    ("payload".into(), J::Arr(payload.collect())),
                    (
                        "axes".into(),
                        J::Arr(axes[components.min(axes.len())..].to_vec().into()),
                    ),
                ]
                .into(),
            ),
        ));
    }
    out
}

/// What the first stage of a cut kernel states from `source`, the unit that lists the stages: every cell of the kernel as that
/// unit records them, in its own description and in the one a stage nests, and the split block.
fn first_stage_members(
    source: &UnitMeta,
    request: &KernelRequest,
    family: &Family,
    lists_stages: bool,
    kept: &mut Vec<(Cow<'static, str>, J)>,
) {
    kept.retain(|(member, _)| member != "cells");
    kept.push(("cells".into(), listed_cells(source)));
    split_block(source, request, family, lists_stages, kept);
}

/// Every cell of a cut kernel as `source`, the unit that lists the stages, records it: a cell a later stage reads is the runtime's
/// own (`internal`) unless the caller declares it.
fn listed_cells(source: &UnitMeta) -> J {
    object(source.body.cells.iter().map(|c| {
        (
            c.name.clone(),
            cell_record(c.op, c.position, c.columns, Some(c.internal)),
        )
    }))
}

/// What the first stage of a cut kernel carries from `source`, the unit that lists the stages: every stage (unless
/// `lists_stages` is false, as in the description a stage nests, which cannot contain itself), the scratch planes and the keyed
/// planes, and `source` itself (its name, digest and slot names), the unit a run loads and binds.
fn split_block(
    source: &UnitMeta,
    request: &KernelRequest,
    family: &Family,
    lists_stages: bool,
    kept: &mut Vec<(Cow<'static, str>, J)>,
) {
    let body = &source.body;
    let source_record = J::Obj(
        vec![
            ("name".into(), text(&source.name)),
            ("digest".into(), text(&source.digest)),
            (
                "slots".into(),
                J::Arr(body.slots.iter().map(|s| text(&s.name)).collect()),
            ),
        ]
        .into(),
    );
    let mut set = |name: &'static str, value: J| {
        kept.retain(|(held, _)| held != name);
        kept.push((name.into(), value));
    };
    if lists_stages {
        let stages = source
            .stages
            .iter()
            .map(|st| stage_record(st, source, request, family));
        set("stages", J::Arr(stages.collect()));
    }
    set("source", source_record);
    let scratch = object(body.team_planes.iter().map(|p| {
        let mut row = vec![
            ("dtype".into(), text(p.dtype.word())),
            ("size".into(), number(p.size)),
        ];
        if p.layout == PlaneLayout::PlaneMajor {
            row.push(("layout".into(), text("plane_major")));
        }
        match p.unit {
            PlaneUnit::Key => {
                if let Some(keyed) = p.keyed.and_then(|k| body.keyed.get(k)) {
                    row.push(("keys".into(), keys_record(keyed)));
                }
            }
            PlaneUnit::Target => row.push((
                "per_target".into(),
                p.target_slot
                    .and_then(|s| body.slots.get(s))
                    .map_or(J::Null, |s| text(&s.name)),
            )),
            PlaneUnit::Once => row.push(("once".into(), J::Bool(true))),
            PlaneUnit::Sample => {}
        }
        if p.fill_promised {
            row.push(("fill".into(), number(p.fill)));
        }
        (p.name.clone(), J::Obj(row.into()))
    }));
    if !matches!(&scratch, J::Obj(o) if o.is_empty()) {
        set("team_planes", scratch);
    }
    let used: Vec<usize> = body
        .team_planes
        .iter()
        .filter_map(|p| p.keyed)
        .chain(
            source
                .stages
                .iter()
                .filter_map(|st| st.team.as_ref()?.keyed),
        )
        .collect();
    let keyed = object(
        body.keyed
            .iter()
            .enumerate()
            .filter(|(at, _)| !used.contains(at))
            .map(|(_, k)| (k.name.clone(), keys_record(k))),
    );
    if !matches!(&keyed, J::Obj(o) if o.is_empty()) {
        set("keyed", keyed);
    }
}

/// One stage as the first stage lists it: the unit that runs it with that unit's own description, the cells it reads and
/// stores and, for a team stage, its team.
fn stage_record(stage: &Stage, source: &UnitMeta, request: &KernelRequest, family: &Family) -> J {
    let list = |items: &[String]| J::Arr(items.iter().map(|i| text(i)).collect());
    let mut record = vec![
        ("kernel".into(), text(&stage.unit.name)),
        (
            "description".into(),
            stage_description(stage, request, family),
        ),
        ("cells_in".into(), list(&stage.cells_in)),
        ("cells_out".into(), list(&stage.cells_out)),
    ];
    if let Some(team) = &stage.team {
        record.push(("team".into(), team_record(team, source)));
    }
    J::Obj(record.into())
}

/// The description of the unit a stage runs, the same function over that unit; null when no unit of the answer is that one.
fn stage_description(stage: &Stage, request: &KernelRequest, family: &Family) -> J {
    family
        .metas
        .iter()
        .find(|m| m.name == stage.unit.name)
        .and_then(|m| parse(&describe(m, request, family, false).to_json()).ok())
        .unwrap_or(J::Null)
}

/// The team of a team stage: its threads, lanes and warps, and the grid it runs over with what that grid is of.
fn team_record(team: &Team, source: &UnitMeta) -> J {
    let body = &source.body;
    let mut out = vec![("threads".into(), number(team.threads))];
    if team.lanes > 1 {
        out.push(("lanes".into(), number(team.lanes)));
    }
    if team.warps > 1 {
        out.push(("warps".into(), number(team.warps)));
    }
    let slot_name = |s: Option<usize>| {
        s.and_then(|s| body.slots.get(s))
            .map_or(J::Null, |s| text(&s.name))
    };
    match team.grid {
        TeamGrid::Keys => {
            out.push(("grid".into(), text("keys")));
            if team.groups > 1 {
                out.push(("groups".into(), number(team.groups)));
            }
            if let Some(keyed) = team.keyed.and_then(|k| body.keyed.get(k)) {
                out.push(("keyed".into(), keys_record(keyed)));
            }
        }
        TeamGrid::Chunks => {
            out.push(("grid".into(), text("chunks")));
            out.push(("of".into(), slot_name(team.of_slot)));
            let status = team
                .status_plane
                .and_then(|p| body.team_planes.get(p))
                .map_or(J::Null, |p| text(&p.name));
            out.push(("status".into(), status));
        }
        TeamGrid::Targets => {
            out.push(("grid".into(), text("targets")));
            out.push(("of".into(), slot_name(team.of_slot)));
        }
        TeamGrid::Lanes => {}
    }
    J::Obj(out.into())
}

/// The keys of a block sum: its width, its axes as `[label, extent]` pairs (`null` for an extent known at run time) and its
/// payload.
fn keys_record(keyed: &Keyed) -> J {
    let axes = keyed
        .axis_labels
        .iter()
        .zip(&keyed.axis_extents)
        .map(|(label, extent)| {
            J::Arr(vec![label.as_deref().map_or(J::Null, text), extent_of(*extent)].into())
        });
    J::Obj(
        vec![
            ("width".into(), number(keyed.width)),
            ("axes".into(), J::Arr(axes.collect())),
            (
                "payload".into(),
                J::Arr(keyed.payload.iter().map(|e| number(*e)).collect()),
            ),
        ]
        .into(),
    )
}

/// A cell's record: its reduction (`arg` before the fold when the cell takes the winner's position) and its columns, and whether
/// it is the kernel's own when `internal` is stated and true.
fn cell_record(op: ReduceOp, position: bool, columns: i64, internal: Option<bool>) -> J {
    let fold = format!("{}{}", if position { "arg" } else { "" }, reduce_word(op));
    let mut record = vec![
        ("op".into(), J::Str(fold.into())),
        ("columns".into(), number(columns)),
    ];
    if internal == Some(true) {
        record.push(("internal".into(), J::Bool(true)));
    }
    J::Obj(record.into())
}

/// The dispatch groups of the unit's body: each by name, branch count and strategy, with the plane its automatic choice counts
/// into and the cost of each branch, the class and stale planes of a segmented group by name and the offsets plane it binds, the
/// unit that classifies, the branch units and the units a run of the group loads. The classify unit's own record of its group is not listed.
fn dispatches(meta: &UnitMeta) -> J {
    let slots = &meta.body.slots;
    let slot_name = |s: Option<usize>| {
        s.and_then(|s| slots.get(s))
            .map_or(J::Null, |s| text(&s.name))
    };
    let listed = meta
        .body
        .dispatches
        .iter()
        .filter(|d| !is_classify_record(d));
    J::Arr(
        listed
            .map(|d| {
                let mut entry = vec![
                    ("name".into(), text(&d.name)),
                    ("K".into(), number(i64::try_from(d.k).unwrap_or(i64::MAX))),
                    ("strategy".into(), text(strategy_word(d.strategy))),
                    ("static_selector".into(), J::Bool(d.static_selector)),
                    (
                        "selector_reads".into(),
                        J::Arr(
                            d.selector_reads
                                .iter()
                                .map(|pair| J::Arr(pair.iter().map(|w| text(w)).collect()))
                                .collect(),
                        ),
                    ),
                ];
                if d.strategy == DispatchStrategy::Auto {
                    entry.push(("mix".into(), slot_name(d.mix_slot)));
                    let branches = d.branch_costs.iter().map(branch_cost).collect();
                    entry.push((
                        "cost".into(),
                        J::Obj(vec![("branches".into(), J::Arr(branches))].into()),
                    ));
                }
                if d.strategy == DispatchStrategy::Segmented {
                    // the class and stale planes are the group's, which the runtime makes for a branch that binds neither
                    entry.push(("class".into(), text(&class_name(&d.name))));
                    entry.push(("stale".into(), text(&stale_name(&d.name))));
                    entry.push(("offsets".into(), slot_name(d.offsets_slot)));
                }
                if let Some(classify) = &d.classify {
                    entry.push(("classify".into(), text(&classify.name)));
                }
                if !d.branches.is_empty() {
                    let units = d.branches.iter().map(|b| text(&b.name)).collect();
                    entry.push(("units".into(), J::Arr(units)));
                }
                let selector = d.classify.as_ref().or(d.sweep.as_ref());
                let group: Vec<J> = d
                    .branches
                    .iter()
                    .chain(selector)
                    .map(|r| {
                        J::Obj(
                            vec![
                                ("name".into(), text(&r.name)),
                                ("digest".into(), text(&r.digest)),
                            ]
                            .into(),
                        )
                    })
                    .collect();
                if matches!(
                    d.strategy,
                    DispatchStrategy::Segmented | DispatchStrategy::Auto
                ) && !group.is_empty()
                {
                    entry.push(("group_units".into(), J::Arr(group.into())));
                }
                J::Obj(entry.into())
            })
            .collect(),
    )
}

/// Whether `d` is the classify unit's own record of its group: a segmented record with no classify unit, no branches and no
/// sweep, whose class slot is set.
fn is_classify_record(d: &Dispatch) -> bool {
    d.strategy == DispatchStrategy::Segmented
        && d.classify.is_none()
        && d.branches.is_empty()
        && d.sweep.is_none()
        && d.class_slot.is_some()
}

/// One branch's operation counts; `stores` is negative when no sink takes the branch's value directly.
fn branch_cost(cost: &BranchCost) -> J {
    J::Obj(
        vec![
            ("arith32".into(), J::Num(cost.arith32)),
            ("arith64".into(), J::Num(cost.arith64)),
            ("special32".into(), J::Num(cost.special32)),
            ("special64".into(), J::Num(cost.special64)),
            ("loads".into(), J::Num(cost.loads)),
            ("gathers".into(), J::Num(cost.gathers)),
            ("chain32".into(), J::Num(cost.chain32)),
            ("chain64".into(), J::Num(cost.chain64)),
            ("chain_special32".into(), J::Num(cost.chain_special32)),
            ("chain_special64".into(), J::Num(cost.chain_special64)),
            ("stores".into(), J::Num(cost.stores.unwrap_or(-1.0))),
            ("unpriced".into(), J::Bool(cost.unpriced)),
        ]
        .into(),
    )
}

/// A record of a mutable or output slot: its name, its kind, its element count, no default, its shape when it is a matrix or
/// more, and `prior` when the body reads its launch-start value.
fn mutable(slot: &Slot) -> J {
    let kind = match (slot.dtype, slot.shape.len()) {
        (WireDtype::Int64, 0) => "int",
        (dtype @ (WireDtype::Int32 | WireDtype::Uint32 | WireDtype::Uint64), _) => dtype.word(),
        (_, 0) => "scalar",
        (_, 1) => "vector",
        (_, 2) => "matrix",
        _ => "tensor",
    };
    let mut entry = vec![
        ("name".into(), text(&slot.name)),
        ("dtype".into(), text(kind)),
        ("width".into(), number(width(slot))),
        ("default".into(), J::Null),
    ];
    if slot.shape.len() >= 2 {
        entry.push((
            "shape".into(),
            J::Arr(slot.shape.iter().map(|e| number(*e)).collect()),
        ));
    }
    if slot.flags & SLOT_PRIOR != 0 {
        entry.push(("prior".into(), J::Bool(true)));
    }
    J::Obj(entry.into())
}

/// The element count of one sample's value of a slot: the product of its extents, 1 for a scalar.
fn width(slot: &Slot) -> i64 {
    slot.shape.iter().product()
}

/// Whether a role binds a plane whose leading extent is a static fact of the body (the sample count trails).
fn sample_shaped(role: SlotRole) -> bool {
    matches!(
        role,
        SlotRole::PlaneIn | SlotRole::Terminated | SlotRole::Mutable | SlotRole::Out
    )
}

/// Whether a role binds a plane whose own length is a run-time quantity.
fn runtime_length(role: SlotRole) -> bool {
    matches!(
        role,
        SlotRole::Lookup | SlotRole::WideIn | SlotRole::PlaneOut
    )
}

/// The wire dtype a slot carries: a real slot carries the unit's scalar type, every other its own element type.
fn wire_word(dtype: WireDtype, scalar: &'static str) -> &'static str {
    match dtype {
        WireDtype::Real => scalar,
        other => other.word(),
    }
}

/// The word of a dispatch strategy.
fn strategy_word(strategy: DispatchStrategy) -> &'static str {
    match strategy {
        DispatchStrategy::Predicated => "predicated",
        DispatchStrategy::Switch => "switch",
        DispatchStrategy::Segmented => "segmented",
        DispatchStrategy::Auto => "auto",
    }
}

/// A list of flags.
fn flags(pattern: &[bool]) -> J {
    J::Arr(pattern.iter().map(|f| J::Bool(*f)).collect())
}

/// An extent, `null` when it is known only at run time (negative).
fn extent_of(extent: i64) -> J {
    if extent < 0 {
        J::Null
    } else {
        number(extent)
    }
}

/// The text value of one of the IR's own constants (a reserved plane name or the separator of a joined name).
fn ir_text(name: &str) -> Option<String> {
    parse(&raptor_ir::consts::constant(name)?)
        .ok()?
        .str()
        .map(str::to_string)
}

/// An object of `members` with each name once: a plane a unit both reads and writes has two slots of one name, and states one fact.
fn object(members: impl Iterator<Item = (String, J)>) -> J {
    let mut once: Vec<(Cow<'static, str>, J)> = vec![];
    for (name, value) in members {
        if !once.iter().any(|(held, _)| *held == name) {
            once.push((name.into(), value));
        }
    }
    J::Obj(once.into())
}

/// A JSON text.
fn text(value: &str) -> J {
    J::Str(value.to_string().into())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "counts and extents are far below 2^53"
)]
/// A JSON number of a count or an extent.
fn number(value: i64) -> J {
    J::Num(value as f64)
}

/// The names of `slots`, as a JSON list: a plane bound under two roles (read and written) is named once.
fn names<'a>(slots: impl Iterator<Item = &'a Slot>) -> J {
    let mut listed: Vec<&str> = vec![];
    for slot in slots {
        if !listed.contains(&slot.name.as_str()) {
            listed.push(&slot.name);
        }
    }
    J::Arr(listed.into_iter().map(text).collect())
}

/// The slots of `slots` that have the role `role`.
fn slots_of(slots: &[Slot], role: SlotRole) -> impl Iterator<Item = &Slot> {
    slots.iter().filter(move |s| s.role == role)
}

/// The text of a name that is a JSON string, or the empty text.
fn key_of(name: &J) -> String {
    match name {
        J::Str(s) => s.to_string(),
        _ => String::new(),
    }
}

/// The record of a uniform slot: its name and whether it is an integer or a float.
fn param(slot: &Slot) -> J {
    let integer = matches!(
        slot.dtype,
        WireDtype::Int64 | WireDtype::Int32 | WireDtype::Uint32
    );
    J::Obj(
        vec![
            ("name".into(), text(&slot.name)),
            ("dtype".into(), text(if integer { "int" } else { "float" })),
        ]
        .into(),
    )
}

/// The launch shape of the unit: its sample axes and group, and the index set and block it states.
fn launch(meta: &UnitMeta) -> J {
    let l = &meta.launch;
    let axes = l
        .sample_labels
        .iter()
        .zip(&l.sample_extents)
        .map(|(label, extent)| {
            J::Obj(
                vec![
                    ("label".into(), label.as_deref().map_or(J::Null, text)),
                    (
                        "extent".into(),
                        if *extent < 0 {
                            J::Null
                        } else {
                            number(*extent)
                        },
                    ),
                ]
                .into(),
            )
        })
        .collect();
    let mut members = vec![(
        "sample_space".into(),
        J::Obj(
            vec![
                ("axes".into(), J::Arr(axes)),
                ("group".into(), number(l.group)),
            ]
            .into(),
        ),
    )];
    let wide = object(
        meta.body
            .team_planes
            .iter()
            .filter(|p| p.wide == WideLayout::WarpTiled)
            .map(|p| {
                (
                    p.name.clone(),
                    J::Obj(vec![("layout".into(), text("warp_tiled"))].into()),
                )
            }),
    );
    if !matches!(&wide, J::Obj(o) if o.is_empty()) {
        members.push(("wide".into(), wide));
    }
    if let Some(count) = l.index_count_slot.and_then(|s| meta.body.slots.get(s)) {
        let set = match l.index_map_slot.and_then(|s| meta.body.slots.get(s)) {
            None => vec![
                ("width".into(), number(32)),
                ("prefix".into(), J::Bool(true)),
                ("count".into(), text(&count.name)),
            ],
            Some(map) => vec![(
                "width".into(),
                number(if map.dtype == WireDtype::Int64 {
                    64
                } else {
                    32
                }),
            )],
        };
        members.push(("index_set".into(), J::Obj(set.into())));
    }
    J::Obj(members.into())
}

/// A typed record's JSON as the description's value type.
fn value_of(json: &Json) -> J {
    parse(&json.to_text()).unwrap_or(J::Null)
}

/// What one target's library states of the unit.
fn target_entry(record: &TargetRecord) -> TargetEntry {
    let thread_box = record.thread_box.as_ref().map_or(J::Null, |b| {
        J::Obj(
            vec![
                ("axis".into(), number(b.axis)),
                ("T".into(), number(b.t)),
                ("stride".into(), number(b.stride)),
            ]
            .into(),
        )
    });
    let facts = record
        .facts
        .iter()
        .map(|fact| {
            let value = match &fact.value {
                FactValue::Text(t) => text(t),
                FactValue::Number(n) => number(*n),
            };
            (fact.name.clone().into(), value)
        })
        .collect();
    TargetEntry {
        entry: record.entry.clone(),
        thread_box,
        steps_reverse: record
            .steps_reverse
            .as_ref()
            .map_or(J::Null, |t| value_of(&t.put())),
        facts: J::Obj(facts),
        block: J::Null,
        team: J::Null,
        plan: J::Null,
        built: None,
    }
}

/// The word the description states a scalar type with.
fn scalar_word(scalar: Precision) -> &'static str {
    match scalar {
        Precision::Float64 => "float64",
        Precision::Float32 => "float32",
        Precision::Emulated => "emulated",
    }
}

/// The word the description states an access class with.
fn access_word(access: Access) -> &'static str {
    match access {
        Access::SampleLocal => "sample_local",
        Access::CrossSampleRead => "cross_sample_read",
        Access::CrossSampleWrite => "cross_sample_write",
    }
}

/// The word the description states a cell's fold with.
fn reduce_word(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum => "sum",
        ReduceOp::Max => "max",
        ReduceOp::Min => "min",
        ReduceOp::All => "all",
    }
}

/// The word the description states a derived unit's role with.
fn derived_role_word(role: DerivedRole) -> &'static str {
    match role {
        DerivedRole::Tape => "tape",
        DerivedRole::TapeFused => "tape_fused",
        DerivedRole::StepVjp => "step_vjp",
        DerivedRole::FusedVjp => "fused_vjp",
        DerivedRole::RefineEntry => "refine_entry",
        DerivedRole::RefineNewton => "refine_newton",
        DerivedRole::RefineVjp => "refine_vjp",
        DerivedRole::StateGuard => "state_guard",
        DerivedRole::StateGuardVjp => "state_guard_vjp",
    }
}

/// The word the description states a slot's role with.
fn role_word(role: SlotRole) -> &'static str {
    match role {
        SlotRole::Mutable => "mutable",
        SlotRole::PlaneIn => "plane_in",
        SlotRole::Lookup => "lookup",
        SlotRole::PlaneOut => "plane_out",
        SlotRole::Uniform => "uniform",
        SlotRole::Terminated => "terminated",
        SlotRole::WideIn => "wide_in",
        SlotRole::Nsamples => "nsamples",
        SlotRole::Out => "out",
        SlotRole::Extent => "extent",
    }
}

#[cfg(test)]
mod tests {
    use super::super::unit_meta::{Body, Launch, PlaneAxes};
    use super::*;

    #[test]
    fn a_plane_bound_under_two_roles_is_named_once() {
        let slot = |role, name: &str| Slot {
            role,
            name: name.into(),
            ..Slot::default()
        };
        let slots = [
            slot(SlotRole::PlaneIn, "x"),
            slot(SlotRole::PlaneOut, "x"),
            slot(SlotRole::PlaneIn, "y"),
        ];
        assert_eq!(
            aerie_record::json::emit(&names(slots.iter())),
            r#"["x","y"]"#
        );
    }

    /// The listing `stated_plane_axes` gives the sink `out` bound with `bound` as its payload and `axes` as the axes its launch
    /// states, when the request declares it with the type `declared` (none when no declaration covers it).
    fn listed(
        declared: Option<&[i64]>,
        bound: &[i64],
        axes: &[(&str, i64)],
    ) -> Option<(Vec<i64>, Vec<String>)> {
        use super::super::request::DeclaredSlot;
        use aether_contract::types::{Dtype, Role};
        let meta = UnitMeta {
            body: Body {
                slots: vec![Slot {
                    role: SlotRole::PlaneOut,
                    name: "out".into(),
                    shape: bound.to_vec(),
                    ..Slot::default()
                }],
                ..Body::default()
            },
            launch: Launch {
                plane_axes: vec![PlaneAxes {
                    slot: 0,
                    labels: axes.iter().map(|(l, _)| Some((*l).into())).collect(),
                    extents: axes.iter().map(|(_, e)| *e).collect(),
                    extent_slots: vec![-1; axes.len()],
                }],
                ..Launch::default()
            },
            ..UnitMeta::default()
        };
        let slot = declared.map(|shape| DeclaredSlot {
            role: Role::PlaneOut,
            shape: shape.to_vec(),
            ..DeclaredSlot::lookup("out", Dtype::F64)
        });
        let listing = stated_plane_axes(&meta, &slot.iter().collect::<Vec<_>>());
        let (_, entry) = listing.into_iter().next()?;
        let payload = entry.get("payload")?.arr().iter().map(J::int).collect();
        let labels = entry.get("axes")?.arr().iter();
        let labels = labels.filter_map(|a| a.get("label")?.str().map(String::from));
        Some((payload, labels.collect()))
    }

    #[test]
    fn a_plane_whose_every_stated_axis_is_payload_is_not_listed() {
        assert_eq!(
            listed(Some(&[71, 71]), &[], &[("row", 71), ("col", 71)]),
            None
        );
    }

    #[test]
    fn the_leading_axes_of_the_declared_rank_are_payload_and_the_rest_are_axes() {
        let key = [("row", 24), ("col", 24), ("key", -1)];
        assert_eq!(
            listed(Some(&[24, 24]), &[], &key),
            Some((vec![24, 24], vec!["key".into()]))
        );
        let input = [("component", 3), ("channel", -1), ("input", 4)];
        assert_eq!(
            listed(Some(&[3]), &[], &input),
            Some((vec![3], vec!["channel".into(), "input".into()]))
        );
    }

    #[test]
    fn a_plane_no_declaration_covers_is_listed_whole() {
        assert_eq!(
            listed(None, &[2], &[("row", 71), ("col", 71)]),
            Some((vec![2], vec!["row".into(), "col".into()]))
        );
    }
}
