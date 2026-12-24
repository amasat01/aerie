//! The cuda AERIE as a loadable object: exports the library's entry table as the one symbol, `aerie_v1`.
//! The symbol lives here, in a crate nothing links, so that the rlib other crates link beside it never defines it.
#![warn(missing_docs)]
use aerie_lowering::aerie_h::ObTable;

/// The build script's device code-generation flags; here only so that their tests run with the crate's.
#[cfg(test)]
#[path = "../gencode.rs"]
mod gencode;

#[no_mangle]
/// The one symbol of the library: the entry table.
pub extern "C" fn aerie_v1() -> *const ObTable {
    aerie_cuda_lib::table()
}
