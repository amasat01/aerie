//! The binary layouts of the door header, `contract/aerie.h`: written by the binding's generator from its parse of the
//! header (check 8), which is red when this file differs from what it writes. Do not edit.
use std::ffi::{c_char, c_int, c_void};

/// The door number, `OB_ABI`.
pub const OB_ABI: u32 = 20;

/// An IR context of the IR door (`rx_ctx`): opaque.
#[repr(C)]
pub struct RxCtx {
    /// Nothing of it is read.
    _opaque: [u8; 0],
}

/// The header's `ob_view`, member for member.
#[repr(C)]
pub struct ObView {
    /// The header's `ob_view.struct_size`.
    pub struct_size: u32,
    /// The header's `ob_view.n_parts`.
    pub n_parts: u32,
    /// The header's `ob_view.code`.
    pub code: *const c_char,
    /// The header's `ob_view.text`.
    pub text: *const c_char,
    /// The header's `ob_view.len`.
    pub len: usize,
    /// The header's `ob_view.part_lens`.
    pub part_lens: [usize; 4],
    /// The header's `ob_view.status`.
    pub status: i32,
    /// The header's `ob_view.reserved`.
    pub reserved: u32,
}

/// The header's `ob_reply`, member for member.
#[repr(C)]
pub struct ObReply {
    /// The header's `ob_reply.struct_size`.
    pub struct_size: u32,
    /// The header's `ob_reply.n_parts`.
    pub n_parts: u32,
    /// The header's `ob_reply.code`.
    pub code: *const c_char,
    /// The header's `ob_reply.text`.
    pub text: *const c_char,
    /// The header's `ob_reply.len`.
    pub len: usize,
    /// The header's `ob_reply.part_lens`.
    pub part_lens: [usize; 4],
    /// The header's `ob_reply.keep`.
    pub keep: *mut c_void,
}

/// The header's `ob_table`, member for member.
#[repr(C)]
pub struct ObTable {
    /// The header's `ob_table.abi`.
    pub abi: u32,
    /// The header's `ob_table.reserved`.
    pub reserved: u32,
    /// The header's `ob_table.name`.
    pub name: *const c_char,
    /// The header's `ob_table.identity`.
    pub identity: *const c_char,
    /// The header's `ob_table.release`.
    pub release: unsafe extern "C" fn(*mut ObReply),
    /// The header's `ob_table.ctx_new`.
    pub ctx_new: unsafe extern "C" fn() -> *mut RxCtx,
    /// The header's `ob_table.ctx_free`.
    pub ctx_free: unsafe extern "C" fn(*mut RxCtx),
    /// The header's `ob_table.last_error`.
    pub last_error: unsafe extern "C" fn(*const RxCtx) -> *const c_char,
    /// The header's `ob_table.last_code`.
    pub last_code: unsafe extern "C" fn(*const RxCtx) -> *const c_char,
    /// The header's `ob_table.load`.
    pub load: unsafe extern "C" fn(*mut RxCtx, *const c_char, usize, *mut u32, usize, *mut usize) -> c_int,
    /// The header's `ob_table.canonical`.
    pub canonical: unsafe extern "C" fn(*mut RxCtx, *const u32, usize, *const c_char, *const c_char, *const c_char, *mut u32) -> c_int,
    /// The header's `ob_table.declare`.
    pub declare: unsafe extern "C" fn(*mut RxCtx, *const c_char, usize, *const c_char) -> c_int,
    /// The header's `ob_table.render`.
    pub render: unsafe extern "C" fn(*mut RxCtx, u32, *const c_char, usize, *mut ObReply) -> i32,
    /// The header's `ob_table.facts`.
    pub facts: unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *mut ObReply) -> i32,
    /// The header's `ob_table.lower`.
    pub lower: unsafe extern "C" fn(*mut RxCtx, *const c_char, usize, *mut ObReply) -> i32,
    /// The header's `ob_table.card`.
    pub card: unsafe extern "C" fn(*const c_char, *mut ObReply) -> i32,
    /// The header's `ob_table.machine`.
    pub machine: unsafe extern "C" fn(*const c_char, *mut ObReply) -> i32,
    /// The header's `ob_table.build`.
    pub build: unsafe extern "C" fn(*const c_char, usize, *const c_char, *mut ObReply) -> i32,
    /// The header's `ob_table.link`.
    pub link: unsafe extern "C" fn(*const c_char, usize, *const c_char, usize, *const c_char, *const c_char, *mut ObReply) -> i32,
    /// The header's `ob_table.state`.
    pub state: unsafe extern "C" fn(*const c_char, *mut ObReply) -> i32,
    /// The header's `ob_table.merge`.
    pub merge: unsafe extern "C" fn(*const c_char, usize, *mut ObReply) -> i32,
    /// The header's `ob_table.raise`.
    pub raise: unsafe extern "C" fn(*const c_char, usize, *mut ObReply) -> i32,
    /// The header's `ob_table.author`.
    pub author: unsafe extern "C" fn(*mut RxCtx, *const u32, usize, *const c_char, *const c_char, usize, *mut ObReply) -> i32,
    /// The header's `ob_table.publish`.
    pub publish: unsafe extern "C" fn(*const c_char, usize, *const c_char, *mut ObReply) -> i32,
    /// The header's `ob_table.writer`.
    pub writer: unsafe extern "C" fn(*mut ObReply) -> i32,
}
