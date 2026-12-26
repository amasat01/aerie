//! The active set of a kernel: when the kind reads an index map (a thinning guard or a set of samples) the unit's walk also binds
//! the map plane and the count plane, and the unit carries the binding of each so the launch runs only the listed samples.
use super::request::{DeclaredSlot, IndexSet, KernelRequest};
use super::{canonical, leaf_slots, Cards, Pending};
use aether_contract::names::binding_name;
use aether_contract::refuse::{bad, not_written, Refusal};
use aether_contract::types::{Active, Dtype, Guard, MapBits, MapFault, Role};
use raptor_ir::record::Ctx;

/// The plane of the index map.
pub(super) const MAP_PLANE: &str = "active_map";
/// The plane that holds the number of listed samples.
pub(super) const COUNT_PLANE: &str = "active_count";
/// The plane of the fault cells a range-checked read of a caller's map claims: the unit declares it, the door makes it.
pub(super) const FAULT_PLANE: &str = "active_fault";

/// The roles a walk's leaves are re-declared with: a written output and a row sum's companion are not leaves.
const LEAF_ROLES: [Role; 7] = [
    Role::PlaneIn,
    Role::WideIn,
    Role::Lookup,
    Role::Terminated,
    Role::Uniform,
    Role::Nsamples,
    Role::Mutable,
];

/// Whether the kernel's kind reads an index map: an active set or a set of samples.
pub(super) fn reads_set(request: &KernelRequest) -> bool {
    request.kind.active_set || request.kind.samples.is_some()
}

/// The index set the kernel's kind reads: the caller's set of samples, else the active set (a map of 32-bit words).
fn index_set(request: &KernelRequest) -> IndexSet {
    request.kind.samples.unwrap_or(IndexSet {
        bits: MapBits::B32,
        prefix: false,
    })
}

/// The planes a unit that reads the kernel's index set binds: the map (none for a prefix), the count, and the fault cells of a
/// caller's map.
pub(super) fn index_planes(request: &KernelRequest) -> Vec<DeclaredSlot> {
    let IndexSet { bits, prefix } = index_set(request);
    let map = (!prefix).then(|| {
        let word = if bits == MapBits::B64 {
            Dtype::integer("i64")
        } else {
            Dtype::integer("int32")
        };
        DeclaredSlot::lookup(MAP_PLANE, word)
    });
    map.into_iter()
        .chain([DeclaredSlot::lookup(COUNT_PLANE, Dtype::integer("uint32"))])
        .chain(caller_map(request).then(fault_plane))
        .collect()
}

/// Whether the unit reads a map the caller builds (not a prefix, not the set the runtime fills): its map read is range-checked.
pub(super) fn caller_map(request: &KernelRequest) -> bool {
    request.kind.samples.is_some_and(|set| !set.prefix)
}

/// Whether the slot `name` of a unit of `request` is the fault cells the door makes: the name is reserved only under a caller's map,
/// so a parameter of that name elsewhere is the caller's own.
pub(super) fn is_fault_cells(request: &KernelRequest, name: &str) -> bool {
    caller_map(request) && name == FAULT_PLANE
}

/// The fault cells of a caller's map: two 64-bit words (the violated slot, the offending word), one for the whole unit.
fn fault_plane() -> DeclaredSlot {
    let mut slot = DeclaredSlot::lookup(FAULT_PLANE, Dtype::integer("i64"));
    slot.shape = vec![2];
    slot
}

/// The step: every unit of a kernel whose kind reads an index map gets the map and count planes declared and its active set.
pub(super) fn set(
    ctx: *mut Ctx,
    request: &KernelRequest,
    _cards: &Cards,
    pending: Vec<Pending>,
) -> Result<Vec<Pending>, Refusal> {
    if !reads_set(request) {
        return Ok(pending);
    }
    pending
        .into_iter()
        .map(|unit| with_map(ctx, request, unit))
        .collect()
}

/// The refusal of a kernel that accumulates across samples under an active set: a construct this build does not write.
fn accumulates(name: &str) -> Refusal {
    not_written(format!(
        "{name:?}: an active set refuses a kernel that accumulates across samples"
    ))
}

/// One unit with its walk widened by the map and count planes. A segmented unit, a unit that accumulates across samples under a
/// thinning guard, a thinning guard a caller asks for none of whose masks the unit binds (a set the runtime fills follows no mask)
/// and a unit that already uses a reserved plane name are refused.
fn with_map(ctx: *mut Ctx, request: &KernelRequest, mut unit: Pending) -> Result<Pending, Refusal> {
    let name = &request.name;
    let what = if request.kind.samples.is_some() {
        "an index set"
    } else {
        "an active set"
    };
    if unit.segment.is_some() {
        return Err(bad(format!(
            "{name:?}: {what} cannot read an index map in a segmented unit"
        )));
    }
    // A caller that declares the map and count planes itself has them re-declared below.
    unit.member
        .declared
        .retain(|slot| slot.name != MAP_PLANE && slot.name != COUNT_PLANE);
    let (walk, _) = canonical(ctx, &unit.member, request.kernel_index_width()?)?;
    let leaves = leaf_slots(ctx, walk)?;
    let sample_set = request.kind.samples;
    if sample_set.is_none() {
        let default = ["terminated".to_string()];
        let masks: &[String] = match &request.kind.guard {
            Guard::Masks(masks) => masks,
            Guard::Default => &default,
            Guard::DataOnly => &[],
        };
        if leaves
            .iter()
            .any(|slot| slot.role == Role::PlaneOut && slot.zeroed)
        {
            return Err(accumulates(name));
        }
        let binds = |mask: &String| {
            leaves
                .iter()
                .any(|s| s.role == Role::Terminated && &s.name == mask)
        };
        // the mask rule belongs to a set a caller asks for, which is built from the caller's mask and follows it; a set the runtime
        // fills lists the live samples whatever they are, and a kernel with no mask has every sample live
        if !request.kind.runtime_set && !masks.iter().any(binds) {
            return Err(bad(format!(
                "{name:?}: an active set needs the kernel to bind the mask the map follows"
            )));
        }
    }
    let IndexSet { bits, prefix } = index_set(request);
    let reserved: &[&str] = if prefix {
        &[COUNT_PLANE]
    } else {
        &[MAP_PLANE, COUNT_PLANE, FAULT_PLANE]
    };
    if let Some(taken) = leaves
        .iter()
        .find(|slot| reserved.contains(&slot.name.as_str()))
    {
        return Err(bad(format!(
            "{name:?}: {:?} is reserved for the index map under {what}; rename that parameter",
            taken.name
        )));
    }
    let mut declared: Vec<DeclaredSlot> = leaves
        .into_iter()
        .filter(|slot| LEAF_ROLES.contains(&slot.role))
        .collect();
    declared.extend(index_planes(request));
    // The companions the caller declared (a compensated total's low word) follow the map planes.
    declared.extend(
        unit.member
            .declared
            .iter()
            .filter(|slot| !LEAF_ROLES.contains(&slot.role))
            .cloned(),
    );
    unit.member.declared = declared;
    let fault = if caller_map(request) {
        let (walk, _) = canonical(ctx, &unit.member, request.kernel_index_width()?)?;
        let at = leaf_slots(ctx, walk)?
            .iter()
            .position(|slot| slot.name == MAP_PLANE)
            .ok_or_else(|| bad(format!("{name:?}: the walk lost the index map plane")))?;
        Some(MapFault {
            binding: binding_name("lookup", 1, FAULT_PLANE)?,
            map_slot: i64::try_from(at).map_err(|_| bad("a slot ordinal out of range"))?,
        })
    } else {
        None
    };
    unit.active = Some(Active {
        map_binding: if prefix {
            None
        } else {
            Some(binding_name("lookup", 0, MAP_PLANE)?)
        },
        count_binding: binding_name("lookup", 0, COUNT_PLANE)?,
        group: request.group,
        map_bits: if prefix { MapBits::B32 } else { bits },
        samples: sample_set.is_some() && (prefix || bits == MapBits::B32),
        fault,
    });
    Ok(unit)
}

#[cfg(test)]
mod tests {
    //! The refusals of an active set are of the kind of what they refuse.
    use super::*;
    use aether_contract::refuse::RefusalKind;

    #[test]
    fn a_kernel_that_accumulates_under_an_active_set_is_a_construct_not_written() {
        let why = accumulates("k");
        assert_eq!(why.kind, RefusalKind::NotWritten);
        assert!(!why.reason.contains("Guard("), "{}", why.reason);
    }
}
