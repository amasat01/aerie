//! The thread box of a kernel: whether its plain entry is written with each thread serving several lanes along a non-fastest
//! axis, and the box's shape. The IR facts (which axis, whether the kernel's control and commits are sample-local) come from the
//! wing analysis; the lanes per thread come from the build card. A box the text of the library's writer cannot hold (a compensated
//! sum, a terminated flag) is dropped by that writer before it renders, and its answer says so.
use super::request::KernelRequest;
use aether_contract::refuse::{fault, Refusal};
use aether_contract::types::ThreadBox;
use raptor_ir::record::Ctx;
use raptor_wings::boxing::choose_box;

/// Decides the thread box of `unit` on its sinks as they stand. A unit that holds values is never boxed (a box of lanes that each
/// bind a slice of every held plane is slower than the unit unboxed), so the caller decides after the held plan, and only for a unit
/// whose plan held no plane, holds no value in the body's frame and wrote no product straight into an output under its condition
/// (that product has no plane, and the boxed form is not shown to spell it).
pub(super) fn decide(
    ctx: *mut Ctx,
    request: &KernelRequest,
    cards: &super::Cards,
    unit: &mut super::Pending,
) -> Result<(), Refusal> {
    if unit.boxable && unit.local.values == 0 && unit.local.guarded == 0 {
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

/// The thread box of a stage over the samples whose sinks are `sinks`, when `may` (the stage may be boxed and its plan held no
/// plane and no value in the body's frame).
pub(super) fn decide_stage(
    ctx: *mut Ctx,
    (request, cards): (&KernelRequest, &super::Cards),
    sinks: &[u32],
    may: bool,
) -> Result<Option<ThreadBox>, Refusal> {
    if !may {
        return Ok(None);
    }
    thread_box(ctx, request, sinks, cards.target.box_lanes())
}

#[cfg(test)]
mod tests {
    use super::super::request::{Body, KernelRequest, SampleAxis};
    use super::super::{planned, Cards, Pending};
    use crate::facts::CardSet;
    use crate::testing::Kind as Target;
    use crate::testing::{load_cards, DOCUMENTS};
    use raptor_ir::door::{rx_ctx_new, RX_OK};
    use raptor_ir::dump::rx_load;
    use raptor_ir::record::Ctx;

    /// The forward-derivative stage of the Cholesky factor, `y = ok ? a @ b : 0` at 33 x 33 with one condition per sample: the
    /// product's one use is an operand of a select against a constant, and the select's one use the whole store of `y`. The condition is
    /// read from a table at the fast axis of two sample axes, which is what lets a box be chosen at all.
    const GUARDED: &str = "raptor.ir.dump/3
n|Leaf|f64|()|None|()|(('kind', 'table_read'), ('role', 'lookup'), ('name', 'tab'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|SampleIndex|i32|()|None|()|()
n|Const|i32|()|None|()|(('literal', 256),)
n|Op|i32|()|None|(#1, #2)|(('kind', 'div'), ('literal', None))
n|Op|i32|()|None|(#3, #2)|(('kind', 'mul'), ('literal', None))
n|Op|i32|()|None|(#1, #4)|(('kind', 'sub'), ('literal', None))
n|At|f64|()|None|(#0, #5)|(('kind', 'at'), ('literal', None), ('edge', 'clamp'))
n|Const|f64|()|None|()|(('literal', 0.0),)
n|Op|bool|()|None|(#6, #7)|(('kind', 'gt'), ('literal', None))
n|Leaf|f64|(33, 33)|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'a'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|Leaf|f64|(33, 33)|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'b'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|Op|f64|(33, 33)|None|(#9, #10)|(('kind', 'mm'), ('literal', None))
n|Op|f64|(33, 33)|None|(#7,)|(('kind', 'splat'), ('literal', None))
n|Op|f64|(33, 33)|None|(#8, #11, #12)|(('kind', 'select'), ('literal', None))
n|Assign|f64|(33, 33)|None|(#13,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))
root|#14
";

    /// The scalar kernel of two sample axes (a sample divided by 256) that reads a table at the fast axis and holds a vector of four
    /// values and their outer product, which is the thread box the host chooses for a unit that holds nothing (its sink is a scalar
    /// write of the sample's own column, which a whole-matrix store is not).
    const BOXABLE: &str = "raptor.ir.dump/3
n|Leaf|f64|()|None|()|(('kind', 'table_read'), ('role', 'lookup'), ('name', 'tab'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|SampleIndex|i32|()|None|()|()
n|Const|i32|()|None|()|(('literal', 256),)
n|Op|i32|()|None|(#1, #2)|(('kind', 'div'), ('literal', None))
n|Op|i32|()|None|(#3, #2)|(('kind', 'mul'), ('literal', None))
n|Op|i32|()|None|(#1, #4)|(('kind', 'sub'), ('literal', None))
n|At|f64|()|None|(#0, #5)|(('kind', 'at'), ('literal', None), ('edge', 'clamp'))
n|Op|f64|()|None|(#3,)|(('kind', 'cast'), ('literal', 'f64'))
n|Op|f64|()|None|(#6, #7)|(('kind', 'add'), ('literal', None))
n|Op|f64|(4,)|None|(#8, #8, #8, #8)|(('kind', 'vec'), ('literal', None))
n|Op|f64|(4, 4)|None|(#9, #9)|(('kind', 'outer'), ('literal', None))
n|Op|f64|()|None|(#10,)|(('kind', 'component'), ('literal', (0, 0)))
n|Assign|f64|()|None|(#11,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'f'), ('axes', ()))
root|#12
";

    /// What the plan decided for the kernel `dump` on `target`: the context, the request, the cards and the units the steps leave.
    fn planned_on(dump: &str, target: Target) -> (*mut Ctx, KernelRequest, Cards, Vec<Pending>) {
        let ctx = rx_ctx_new();
        // SAFETY: `ctx` is the live context just made.
        assert_eq!(
            unsafe { raptor_wings::declare::rw_declare_kinds(ctx) },
            RX_OK
        );
        let (mut roots, mut found) = ([0u32; 8], 0);
        // SAFETY: `ctx` is live; the text and the buffers outlive the call.
        let status = unsafe {
            rx_load(
                ctx,
                dump.as_ptr().cast(),
                dump.len(),
                roots.as_mut_ptr(),
                roots.len(),
                &raw mut found,
            )
        };
        assert_eq!((status, found), (RX_OK, 1));
        let mut request = KernelRequest::from_json(
            r#"{"name": "k", "precision": "Float64", "target": "host", "kind": {"guard": "Default", "active_set": false, "sink": "Plain"}, "body": {"Plain": {"name": "k", "sinks": [0], "declared": [], "exempt": []}}}"#,
        )
        .unwrap();
        if target == Target::Device {
            request.target = "accel".into();
            request.image_format = Some("Blob".to_string());
        }
        request.facts = match target {
            Target::Host => crate::testing::host_facts(),
            Target::Device => crate::testing::device_facts(None),
        };
        request.sample_space = [("slow", None), ("fast", Some(256))]
            .iter()
            .map(|(label, extent)| SampleAxis {
                label: Some((*label).into()),
                extent: *extent,
            })
            .collect();
        let Body::Plain(member) = &mut request.body else {
            unreachable!("a plain request")
        };
        member.sinks = vec![roots[0]];
        let docs = CardSet::new(DOCUMENTS);
        let cards: Cards = load_cards(&request, &docs).unwrap();
        let units = planned(ctx, &request, &cards, &docs).unwrap();
        (ctx, request, cards, units)
    }

    /// Oracle: the product of the stage has no plane or frame array and is counted as guarded once, on the host and on the device,
    /// and the unit is not a thread box.
    #[test]
    fn the_product_of_a_stage_written_straight_into_its_store_has_no_plane_and_is_counted_as_guarded(
    ) {
        for target in [Target::Host, Target::Device] {
            let (_, _, _, units) = planned_on(GUARDED, target);
            assert_eq!(units.len(), 1, "{target:?}");
            let unit = &units[0];
            assert_eq!(unit.local.guarded, 1, "{target:?}");
            assert_eq!(unit.local.values, 0, "{target:?}");
            assert!(
                unit.note.as_ref().is_none_or(|note| note.planes.is_empty()),
                "{target:?}"
            );
            assert!(unit.thread_box.is_none(), "{target:?}");
        }
    }

    /// Oracle: a unit that holds nothing is a thread box; the same unit with a product the plan wrote straight into its store (the
    /// plan's `guarded` count above zero, which also leaves no plane behind) is not.
    #[test]
    fn a_unit_with_a_guarded_product_is_not_a_thread_box_and_one_without_is() {
        for target in [Target::Host, Target::Device] {
            let (ctx, request, cards, mut units) = planned_on(BOXABLE, target);
            let unit = &mut units[0];
            assert!(unit.thread_box.is_some(), "{target:?}: the control boxes");
            unit.thread_box = None;
            unit.local.guarded = 1;
            super::decide(ctx, &request, &cards, unit).unwrap();
            assert!(unit.thread_box.is_none(), "{target:?}");
            unit.local.guarded = 0;
            super::decide(ctx, &request, &cards, unit).unwrap();
            assert!(unit.thread_box.is_some(), "{target:?}");
        }
    }
}
