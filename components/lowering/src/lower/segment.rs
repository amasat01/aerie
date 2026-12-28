//! The segmented split of a kernel: a kernel with one dispatch that splits by branch lowers to one unit per branch, each launched
//! over one run of the segmented input, and (for a selector the kernel never writes) a last unit that writes each sample's class.
//! The IR of the units comes from the wing analysis; this module turns each branch into a pending unit for the write step. A kernel
//! with one automatic dispatch whose selector no sink writes gets the same units beside its fused unit when its request asks.
//! The units of a group are planned as one, so a derived kernel of them is stated against the slot table of that plan (`planned`).
use super::request::{Body, DeclaredSlot, KernelRequest, Member, UnitAnswer};
use super::unit_meta::{DispatchStrategy, Slot as MetaSlot, SlotRole, UnitMeta};
use super::{canonical, corrections, corrections_of, finished_slot, walk_of, wing, Cards, Pending};
use aether_contract::names::binding_name;
use aether_contract::refuse::{fault, not_written, Refusal};
use aether_contract::types::{Access, Dtype, Role, Segment};
use raptor_ir::record::Ctx;
use raptor_ir::value::{ttype_val, Val};
use raptor_wings::segment::{
    auto_dispatch, branch_sinks, class_sinks, group_name, offsets_name, segmented_dispatch,
    SegmentedDispatch,
};
use rcore::integers::IndexWidth;
use std::borrow::Cow;

/// The plane of the fused-steps word, which the access class does not read.
pub(super) const FUSED_STEPS_PLANE: &str = raptor_wings::cells::FUSED_STEPS_PLANE;

/// Whether the selector of the walk's dispatch number `index` is one no sink of the kernel writes (the walk's own listing).
fn selector_is_static(ctx: *mut Ctx, walk: u32, index: usize) -> Result<bool, Refusal> {
    walk_of(ctx, walk)?
        .static_selector
        .get(index)
        .copied()
        .ok_or_else(|| fault("a dispatch listing without the dispatch"))
}

/// The dispatch group a branch unit belongs to.
#[derive(Clone)]
pub(crate) struct Group {
    /// The group's name.
    pub name: String,
    /// The unit that writes the classes, for a selector the kernel never writes.
    pub classify: Option<String>,
    /// The group's number of branches.
    pub k: usize,
    /// The branch units in selector-value order; none on the record of the classify unit.
    pub branches: Vec<String>,
    /// The unit that sweeps the stale samples, for a selector the kernel writes.
    pub sweep: Option<String>,
    /// The `(role, name)` slots the selector reads in the kernel's walk, sorted.
    pub selector_reads: Vec<(String, String)>,
}

/// The segmented split as a step: a kernel with a segmented dispatch becomes one pending unit per branch in order, and (for a
/// selector the kernel never writes) a last unit that writes the classes. A kernel whose request asks for the segmented set of its
/// automatic group (`auto_segmented_set`) keeps its fused unit, which then names those units, and gets them after it. Any other
/// unit passes on.
pub(super) fn split(
    ctx: *mut Ctx,
    request: &KernelRequest,
    _cards: &Cards,
    pending: Vec<Pending>,
) -> Result<Vec<Pending>, Refusal> {
    let mut units = vec![];
    for unit in pending {
        if let Some((branches, _)) = branches(ctx, request, &unit.member, Find::Segmented)? {
            units.extend(branches);
            continue;
        }
        let asked = request.settings.auto_segmented_set && matches!(request.body, Body::Plain(_));
        let found = match asked {
            true => branches(ctx, request, &unit.member, Find::Auto)?,
            false => None,
        };
        match found {
            Some((branches, group)) => {
                units.push(Pending {
                    auto_set: Some(group),
                    ..unit
                });
                units.extend(branches);
            }
            None => units.push(unit),
        }
    }
    Ok(units)
}

/// Which dispatch of a walk a split is made of.
#[derive(Clone, Copy, PartialEq)]
enum Find {
    /// The dispatch pinned to the segmented strategy: its units replace the kernel's.
    Segmented,
    /// The one automatic dispatch: its units come beside the fused kernel.
    Auto,
}

/// A segmented dispatch, whether its selector is one no sink of the kernel writes, and the `(role, name)` slots the selector reads.
type Split = (SegmentedDispatch, bool, Vec<(String, String)>);

/// The segmented dispatch of a body, whether its selector is one no sink of the kernel writes and the slots the selector reads, or
/// none when the body has no segmented dispatch.
fn split_of(
    ctx: *mut Ctx,
    member: &Member,
    find: Find,
    width: IndexWidth,
) -> Result<Option<Split>, Refusal> {
    // the probe walk binds no declared plane but the correction planes, which a walk of a compensated accumulate needs
    let bare = Member {
        declared: corrections(&member.declared),
        force: None,
        exempt: vec![FUSED_STEPS_PLANE.to_string()],
        ..member.clone()
    };
    let (walk, _) = canonical(ctx, &bare, width)?;
    // SAFETY: `ctx` is the live context the caller holds.
    let context = unsafe { &*ctx };
    let found = match find {
        Find::Segmented => segmented_dispatch(context, walk),
        Find::Auto => auto_dispatch(context, walk),
    };
    let Some(split) = found.map_err(wing)? else {
        return Ok(None);
    };
    let fixed = selector_is_static(ctx, walk, split.index)?;
    let reads = walk_of(ctx, walk)?
        .selector_reads
        .get(split.index)
        .cloned()
        .ok_or_else(|| fault("a dispatch listing without the dispatch"))?;
    // an automatic group gets units only when nothing writes its selector: the sweep of a moving selector is the segmented kernel's own
    Ok(Some((split, fixed, reads)).filter(|(_, fixed, _)| *fixed || find == Find::Segmented))
}

/// The units a split lowers to and the group they form, or none when the kernel has no dispatch of the kind asked for.
fn branches(
    ctx: *mut Ctx,
    request: &KernelRequest,
    member: &Member,
    find: Find,
) -> Result<Option<(Vec<Pending>, Group)>, Refusal> {
    let Some((split, fixed, selector_reads)) =
        split_of(ctx, member, find, request.kernel_index_width()?)?
    else {
        return Ok(None);
    };
    if !fixed && !matches!(request.body, Body::Plain(_)) {
        return Err(not_written(format!(
            "kernel {:?}: the sweep unit of a segmented group with a dynamic selector in a chain or a fused kernel",
            request.name
        )));
    }
    let group = group_name(split.index);
    let offsets = offsets_name(&group);
    let classify = format!("{}__cls", request.name);
    let ours = Group {
        name: group.clone(),
        classify: fixed.then(|| classify.clone()),
        k: split.branches,
        branches: (0..split.branches)
            .map(|branch| format!("{}__k{branch}", request.name))
            .collect(),
        sweep: (!fixed).then(|| sweep_name(&request.name)),
        selector_reads,
    };
    // a branch unit is guarded by every mask the kernel declares, whether or not one of its sinks reads it
    let masks: Vec<DeclaredSlot> = member
        .declared
        .iter()
        .filter(|slot| slot.role == Role::Terminated)
        .cloned()
        .collect();
    let mut units = vec![];
    for branch in 0..split.branches {
        // SAFETY: the caller's context is not read elsewhere while the units are made.
        let made = branch_sinks(unsafe { &mut *ctx }, &member.sinks, &split, branch, !fixed)
            .map_err(wing)?;
        let segment = Segment {
            offsets_binding: binding_name("lookup", 0, &offsets)?,
            j: branch as i64,
        };
        let name = ours.branches[branch].clone();
        let mut kept = corrections_of(ctx, &member.declared, &made);
        kept.extend(masks.iter().cloned());
        units.push(Pending {
            member: unit_member(
                ctx,
                (name, kept),
                made,
                (Some((&offsets, !fixed)), request.kernel_index_width()?),
            ),
            segment: Some(segment),
            one_step: None,
            active: None,
            lanes: None,
            boxable: false,
            thread_box: None,
            local: raptor_wings::held::HeldFrame::default(),
            note: None,
            team: None,
            warp: false,
            group: Some(ours.clone()),
            auto_set: None,
            exports_block: true,
        });
    }
    if fixed {
        // SAFETY: the caller's context is not read elsewhere while the unit is made.
        let sinks = class_sinks(unsafe { &mut *ctx }, &split).map_err(wing)?;
        units.push(Pending {
            member: unit_member(
                ctx,
                (classify, vec![]),
                sinks,
                (None, request.kernel_index_width()?),
            ),
            segment: None,
            one_step: None,
            active: None,
            lanes: None,
            boxable: false,
            thread_box: None,
            local: raptor_wings::held::HeldFrame::default(),
            note: None,
            team: None,
            warp: false,
            group: Some(Group {
                classify: None,
                branches: vec![],
                sweep: None,
                ..ours.clone()
            }),
            auto_set: None,
            exports_block: true,
        });
    }
    Ok(Some((units, ours)))
}

/// Whether `units` are one kernel cut into stages: the unit that lists the stages comes first and has no entry of its own. Its
/// slots are what the caller binds over the whole kernel, the table a derived unit of the kernel is stated against.
pub(super) fn lists_stages(units: &[UnitAnswer]) -> bool {
    units
        .first()
        .is_some_and(|lister| lister.texts.is_empty() && !lister.meta.stages.is_empty())
}

/// The unit a kernel's units are planned as, which is the unit its derived units are stated against: for a kernel of one unit that
/// unit; for a kernel cut into stages the unit that lists them; for the units of one segmented group with a static selector the first branch unit with the slots the runtime joins to it
/// when it loads the group (its own slots, then each other member's slot that no earlier slot names, the group's own planes left
/// out), so that the slot indices of a derived record are those of the plan the caller binds. Any other kernel of several units
/// has no such table and is refused by name, as is a group whose selector the kernel writes (its sweep unit joins more planes).
pub(super) fn planned<'a>(
    units: &'a [UnitAnswer],
    kernel: &str,
) -> Result<Cow<'a, UnitMeta>, Refusal> {
    let first = &units[0].meta;
    let group = first
        .body
        .dispatches
        .iter()
        .find(|d| d.strategy == DispatchStrategy::Segmented && !d.branches.is_empty());
    let Some(group) = group else {
        return match units {
            [_] => Ok(Cow::Borrowed(first)),
            _ if lists_stages(units) => Ok(Cow::Borrowed(first)),
            _ => Err(not_written(format!(
                "derived kernel {kernel}: a set over a kernel that lowers to {} units that are neither the stages of one cut kernel nor a dispatch group's",
                units.len()
            ))),
        };
    };
    let Some(classify) = &group.classify else {
        return Err(not_written(format!(
            "derived kernel {kernel}: a set over the dispatch group {}, whose selector the kernel writes",
            group.name
        )));
    };
    let find = |name: &str| {
        units
            .iter()
            .map(|u| &u.meta)
            .find(|m| m.name == name)
            .ok_or_else(|| {
                fault(format!(
                    "the unit {name} of the group {} is not in the answer",
                    group.name
                ))
            })
    };
    let mut members = group
        .branches
        .iter()
        .map(|r| find(&r.name))
        .collect::<Result<Vec<_>, _>>()?;
    let branch_count = members.len();
    members.push(find(&classify.name)?);
    let mut slots = first.body.slots.clone();
    let mut class_slot = group.class_slot;
    for (at, member) in members.into_iter().enumerate() {
        if member.name == first.name {
            continue;
        }
        let record = member.body.dispatches.iter().find(|d| d.name == group.name);
        let is_branch = at < branch_count;
        for (j, slot) in member.body.slots.iter().enumerate() {
            if is_branch && record.and_then(|d| d.offsets_slot) == Some(j) {
                continue;
            }
            if !is_branch && record.and_then(|d| d.class_slot) == Some(j) {
                // the classify unit's class plane is the group's one, which the runtime makes if no branch holds it
                if class_slot.is_none() {
                    slots.push(slot.clone());
                    class_slot = Some(slots.len() - 1);
                }
                continue;
            }
            if !slots.iter().any(|held| named_like(held, slot)) {
                slots.push(slot.clone());
            }
        }
    }
    let mut grown = first.clone();
    grown.body.slots = slots;
    Ok(Cow::Owned(grown))
}

/// Whether the slot `held` of a group's table is the one `slot` of another member names: the same name, except that the sample
/// count of a member is not a plane of that name.
fn named_like(held: &MetaSlot, slot: &MetaSlot) -> bool {
    held.name == slot.name && (slot.role != SlotRole::Nsamples || held.role == SlotRole::Nsamples)
}

/// The name of the sweep unit of the kernel `name`.
fn sweep_name(name: &str) -> String {
    format!("{name}__sweep")
}

/// The request of the sweep unit of a segmented group whose selector the kernel writes: the same kernel with its dispatch lowered
/// as a switch and its kind's guard an active set, which the lowering then writes like any such kernel. None for any other kernel.
pub(super) fn sweep_request(
    ctx: *mut Ctx,
    request: &KernelRequest,
) -> Result<Option<KernelRequest>, Refusal> {
    let Body::Plain(member) = &request.body else {
        return Ok(None);
    };
    let Some((split, false, _)) =
        split_of(ctx, member, Find::Segmented, request.kernel_index_width()?)?
    else {
        return Ok(None);
    };
    // SAFETY: the caller's context is not read elsewhere while the sweep's IR is made.
    let context = unsafe { &mut *ctx };
    let node = &context.nodes[split.node as usize];
    let operands = node.ops.clone();
    let tt = ttype_val(&node.dtype, &node.shape, node.tag.as_deref());
    let class = context
        .table
        .find("Dispatch")
        .ok_or_else(|| fault("no plain dispatch class"))?;
    let branches = operands[1..].iter().map(|&b| Val::Node(b)).collect();
    let given = [
        ("selector".to_string(), Val::Node(operands[0])),
        ("branches".to_string(), Val::Tuple(branches)),
        ("ttype".to_string(), tt),
    ];
    let switch = context.new_from(class, &given).map_err(wing)?;
    let swapped = [(split.node, switch)].into_iter().collect();
    let sinks = context.substitute(&member.sinks, &swapped).map_err(wing)?;
    let name = sweep_name(&request.name);
    let mut twin = request.clone();
    twin.name = name.clone();
    twin.one_step = None;
    twin.kind.active_set = true;
    twin.kind.runtime_set = true;
    twin.body = Body::Plain(Member {
        name,
        sinks,
        ..member.clone()
    });
    Ok(Some(twin))
}

/// The body of one split unit: its walk declares the offsets plane for a branch unit (floored to the cross-sample access class
/// when the branch is guarded), the slots `kept` of the kernel's own, and the finished-count plane for a finishing one.
fn unit_member(
    ctx: *mut Ctx,
    (name, kept): (String, Vec<DeclaredSlot>),
    sinks: Vec<u32>,
    (branch, width): (Option<(&str, bool)>, IndexWidth),
) -> Member {
    let mut member = Member {
        name,
        sinks,
        declared: branch
            .iter()
            .map(|(offsets, _)| DeclaredSlot::lookup(offsets, Dtype::integer("i64")))
            .chain(kept)
            .collect(),
        force: branch
            .filter(|(_, guarded)| *guarded)
            .map(|_| Access::CrossSampleWrite),
        exempt: vec![FUSED_STEPS_PLANE.to_string()],
    };
    member.declared.extend(finished_slot(ctx, &member, width));
    member
}

#[cfg(test)]
mod tests {
    //! The units a kernel's segmented form gets, on a kernel of one two-branch dispatch over a plane `k`: asked of an automatic group
    //! with a static selector it names the set; with a selector the kernel writes it names none, as for any other kernel.
    use super::super::derived::{DerivedFacts, DerivedKernel};
    use super::super::links::LinkFact;
    use super::super::lower;
    use super::super::unit_meta::{DerivedRole, LinkForm, LinkWhat};
    use super::*;
    use crate::testing::{host_facts, TestHost};
    use raptor_ir::door::{rx_ctx_free, rx_ctx_new, RX_OK};
    use raptor_ir::dump::rx_load;

    /// The dump of the kernel `y = dispatch(k; x + 1, x * 2)` with the dispatch of the given class, and (when `moving`) a second sink
    /// that writes the plane `k`, so that no sink-free selector is left. The sinks are the last roots.
    fn dump(class: &str, moving: bool) -> String {
        let mut lines = vec![
            "raptor.ir.dump/3".to_string(),
            "n|Leaf|i32|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('quantity', None), ('wire_index', 0), ('sorted', False))".into(),
            "n|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))".into(),
            "n|Op|f64|()|None|(#1, #1)|(('kind', 'add'), ('literal', None))".into(),
            "n|Op|f64|()|None|(#1, #1)|(('kind', 'mul'), ('literal', None))".into(),
            format!("n|{class}|f64|()|None|(#0, #2, #3)|()"),
            "n|Assign|f64|()|None|(#4,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'))".into(),
        ];
        let sinks = if moving {
            lines.push("n|Assign|i32|()|None|(#0,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'k'))".into());
            vec![5, 6]
        } else {
            vec![5]
        };
        lines.extend(sinks.iter().map(|at| format!("root|#{at}")));
        lines.join("\n") + "\n"
    }

    /// The request of a plain kernel named `k` and its member over the sinks of the dump, run by `check` with the context.
    fn with_kernel(
        class: &str,
        moving: bool,
        check: impl FnOnce(*mut Ctx, &KernelRequest, &Member),
    ) {
        let text = dump(class, moving);
        let ctx = rx_ctx_new();
        // SAFETY: `ctx` is the live context just made and nothing else holds it.
        raptor_wings::declare::declare_kinds(unsafe { &mut *ctx }).unwrap();
        let mut roots = vec![0u32; 16];
        let mut count = 0;
        // SAFETY: `ctx` is the live context just made; the text and the buffers outlive the call.
        let status = unsafe {
            rx_load(
                ctx,
                text.as_ptr().cast(),
                text.len(),
                roots.as_mut_ptr(),
                roots.len(),
                &mut count,
            )
        };
        assert_eq!(status, RX_OK, "{:?}", unsafe { (*ctx).err.clone() });
        let request = KernelRequest::from_json(
            r#"{"name": "k", "precision": "Float64", "target": "host", "kind": {"guard": "Default", "active_set": false, "sink": "Plain"}, "body": {"Plain": {"name": "k", "sinks": [0], "declared": [], "exempt": []}}}"#,
        )
        .unwrap();
        let member = Member {
            name: "k".into(),
            sinks: roots[count - if moving { 2 } else { 1 }..count].to_vec(),
            declared: vec![],
            force: None,
            exempt: vec![],
        };
        check(ctx, &request, &member);
        // SAFETY: the context is not used again.
        unsafe { rx_ctx_free(ctx) };
    }

    #[test]
    fn an_automatic_group_with_a_static_selector_gets_the_set_a_segmented_one_gets() {
        with_kernel("AutoDispatch", false, |ctx, request, member| {
            let (units, group) = branches(ctx, request, member, Find::Auto)
                .unwrap()
                .expect("a set");
            assert_eq!((group.name.as_str(), group.k), ("dispatch0", 2));
            assert_eq!(group.branches, ["k__k0", "k__k1"]);
            assert_eq!(group.classify.as_deref(), Some("k__cls"));
            assert!(group.sweep.is_none());
            let names: Vec<&str> = units.iter().map(|u| u.member.name.as_str()).collect();
            assert_eq!(names, ["k__k0", "k__k1", "k__cls"]);
        });
        with_kernel("SegmentedDispatch", false, |ctx, request, member| {
            let (_, group) = branches(ctx, request, member, Find::Segmented)
                .unwrap()
                .expect("a split");
            assert_eq!(group.branches, ["k__k0", "k__k1"]);
            assert!(branches(ctx, request, member, Find::Auto)
                .unwrap()
                .is_none());
        });
    }

    #[test]
    fn an_automatic_group_whose_selector_the_kernel_writes_gets_no_set_and_it_is_no_error() {
        with_kernel("AutoDispatch", true, |ctx, request, member| {
            assert!(branches(ctx, request, member, Find::Auto)
                .unwrap()
                .is_none());
        });
        // the same kernel pinned to the segmented strategy is split, with the sweep unit of its moving selector
        with_kernel("SegmentedDispatch", true, |ctx, request, member| {
            let (_, group) = branches(ctx, request, member, Find::Segmented)
                .unwrap()
                .expect("a split");
            assert_eq!(group.sweep.as_deref(), Some("k__sweep"));
            assert!(group.classify.is_none());
        });
    }

    #[test]
    fn every_branch_unit_declares_each_mask_of_the_kernel_whether_or_not_a_sink_reads_it() {
        for moving in [false, true] {
            with_kernel("SegmentedDispatch", moving, |ctx, request, member| {
                let mask = |name: &str| DeclaredSlot {
                    role: Role::Terminated,
                    ..DeclaredSlot::lookup(name, Dtype::Bool)
                };
                let member = Member {
                    declared: vec![mask("terminated"), mask("rejected")],
                    ..member.clone()
                };
                let (units, group) = branches(ctx, request, &member, Find::Segmented)
                    .unwrap()
                    .expect("a split");
                for unit in &units[..group.k] {
                    let masks: Vec<&str> = unit
                        .member
                        .declared
                        .iter()
                        .filter(|slot| slot.role == Role::Terminated)
                        .map(|slot| slot.name.as_str())
                        .collect();
                    assert_eq!(masks, ["terminated", "rejected"], "{}", unit.member.name);
                }
            });
        }
    }

    /// The answer for the host to the kernel `y = dispatch(k; x + 1, x * 2)` pinned to the segmented strategy, with the same kernel
    /// as its own reverse, stating a value link for each plane the kernel reads.
    fn lowered_with_reverse() -> (Vec<UnitAnswer>, Vec<UnitAnswer>) {
        let mut answer = None;
        with_kernel("SegmentedDispatch", false, |ctx, request, member| {
            let link = |plane: &str| LinkFact {
                slot: plane.into(),
                what: LinkWhat::PrimalSlot,
                form: LinkForm::Value,
                of: Some(plane.into()),
                reduced: false,
            };
            let own = KernelRequest {
                facts: host_facts(),
                body: Body::Plain(member.clone()),
                ..request.clone()
            };
            let reverse = Member {
                name: "k_vjp".into(),
                ..member.clone()
            };
            let derived = DerivedKernel {
                request: KernelRequest {
                    name: "k_vjp".into(),
                    body: Body::Plain(reverse),
                    ..own.clone()
                },
                role: DerivedRole::StepVjp,
                facts: DerivedFacts {
                    links: vec![link("x"), link("k")],
                    ..DerivedFacts::default()
                },
            };
            let request = KernelRequest {
                derived: vec![derived],
                ..own
            };
            answer = Some(
                lower(&TestHost, ctx, &request.to_json(), &request.facts)
                    .unwrap()
                    .units,
            );
        });
        let units = answer.expect("an answer");
        let (primal, reverse) = units.split_at(units.len() / 2);
        (primal.to_vec(), reverse.to_vec())
    }

    #[test]
    fn a_derived_kernel_of_a_segmented_group_lowers_to_a_group_of_its_own_stated_against_the_joined_slot_table(
    ) {
        let (primal, reverse) = lowered_with_reverse();
        let names = |units: &[UnitAnswer]| -> Vec<String> {
            units.iter().map(|u| u.meta.name.clone()).collect()
        };
        assert_eq!(names(&primal), ["k__k0", "k__k1", "k__cls"]);
        assert_eq!(names(&reverse), ["k_vjp__k0", "k_vjp__k1", "k_vjp__cls"]);
        // the record is on the first unit alone, and states the primal's first unit
        let record = reverse[0]
            .meta
            .derived
            .as_ref()
            .expect("the first unit's record");
        assert_eq!(record.of_unit, 0);
        assert!(reverse[1..].iter().all(|u| u.meta.derived.is_none()));
        // oracle: the table the runtime joins to the first branch unit (the unit's slots, then the other members' that no earlier
        // slot names, the offsets planes of the branches left out): `x` is the first branch's own, `k` is the classify unit's
        let joined = |units: &[UnitAnswer]| -> Vec<String> {
            let mut table: Vec<String> = units[0]
                .meta
                .body
                .slots
                .iter()
                .map(|s| s.name.clone())
                .collect();
            for unit in &units[1..] {
                for slot in &unit.meta.body.slots {
                    if !slot.name.ends_with("_offsets") && !table.contains(&slot.name) {
                        table.push(slot.name.clone());
                    }
                }
            }
            table
        };
        let (table, primal_table) = (joined(&reverse), joined(&primal));
        let at =
            |table: &[String], name: &str| table.iter().position(|n| n == name).unwrap() as i32;
        let links: Vec<(i32, i32)> = record
            .links
            .iter()
            .map(|l| (l.slot as i32, l.of_slot.unwrap() as i32))
            .collect();
        assert_eq!(
            links,
            [
                (at(&table, "x"), at(&primal_table, "x")),
                (at(&table, "k"), at(&primal_table, "k"))
            ]
        );
        assert!(
            at(&primal_table, "k") >= units_own(&primal),
            "the selector is a slot the first unit does not hold"
        );
    }

    /// The number of slots the first unit of `units` holds itself.
    fn units_own(units: &[UnitAnswer]) -> i32 {
        units[0].meta.body.slots.len() as i32
    }

    /// The refusal of the set of the segmented kernel `y = dispatch(k; x + 1, x * 2)` (its selector written by a second sink when
    /// `moving`) with itself as a derived kernel of `role`.
    fn refused_set(moving: bool, role: DerivedRole) -> String {
        let mut reason = String::new();
        with_kernel("SegmentedDispatch", moving, |ctx, request, member| {
            let own = KernelRequest {
                facts: host_facts(),
                body: Body::Plain(member.clone()),
                ..request.clone()
            };
            let reverse = KernelRequest {
                name: "k_vjp".into(),
                body: Body::Plain(Member {
                    name: "k_vjp".into(),
                    ..member.clone()
                }),
                ..own.clone()
            };
            let stated = KernelRequest {
                derived: vec![DerivedKernel {
                    request: reverse,
                    role,
                    facts: DerivedFacts::default(),
                }],
                ..own
            };
            reason = lower(&TestHost, ctx, &stated.to_json(), &stated.facts)
                .unwrap_err()
                .reason;
        });
        reason
    }

    #[test]
    fn a_set_over_a_group_with_a_written_selector_and_a_role_other_than_a_step_vjp_are_refused_by_name(
    ) {
        assert!(
            refused_set(true, DerivedRole::StepVjp)
                .contains("derived kernel k: a set over the dispatch group dispatch0, whose selector the kernel writes")
        );
        assert!(refused_set(false, DerivedRole::Tape).contains(
            "derived kernel k_vjp: the role Tape over a kernel that lowers to several units"
        ));
    }
}
