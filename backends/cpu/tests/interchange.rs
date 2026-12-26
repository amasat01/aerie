//! The host library's answer to which loops of a walk it runs interchanged, read through the IR's door.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use aerie_cpu_lib::Cpu;
use aerie_lowering::backend::Backend;
use aether_contract::refuse::RefusalKind;
use raptor_ir::door::{rx_ctx_free, rx_ctx_new};

#[test]
fn the_host_library_refuses_by_name_a_walk_the_context_does_not_hold_and_a_missing_context() {
    let ctx = rx_ctx_new();
    let why = Cpu::interchanged_loops(ctx, 99).unwrap_err();
    // SAFETY: `ctx` was made above and is not used again.
    unsafe { rx_ctx_free(ctx) };
    assert_ne!(why.kind, RefusalKind::Fault, "{}", why.reason);
    let why = Cpu::interchanged_loops(std::ptr::null_mut(), 0).unwrap_err();
    assert!(why.reason.starts_with("interchanged loops: "), "{why:?}");
}
