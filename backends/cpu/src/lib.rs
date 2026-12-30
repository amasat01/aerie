//! The cpu AERIE: the library that lowers kernels for the host. It serves the host target alone, ships the host's data
//! documents beside the library, and offers the entry table every AERIE hands out; the `door` package beside it exports that table as the one symbol, `aerie_v1`.
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
use aerie_lowering::aerie_h::ObTable;
use aerie_lowering::backend::{Backend, Writer};
use aerie_lowering::door::table as door_table;
use aerie_lowering::facts::{CardSet, Failed};
use aerie_lowering::lower::card::{declared_settings, SettingKind, TargetCards};
use aerie_lowering::lower::door_refusal;
use aerie_lowering::lower::request::KernelRequest;
use aether_contract::json::Json;
use aether_contract::names::UNROLL_LIMIT;
use aether_contract::refuse::Refusal;
use raptor_ir::door::{RX_OK, RX_TRUNC};
use raptor_ir::record::Ctx;
use std::ffi::CStr;
use std::sync::OnceLock;
use toolkit::{Env, Toolkit};

pub mod card;
mod compiler_family;
mod host;
mod host_build;
pub mod host_facts;
pub mod host_state;
mod identity;
mod raise;
mod unit_build;

/// The table's abi number, read from contract/aerie.h by the build script (the one source of it).
const ABI: u32 = include!(concat!(env!("OUT_DIR"), "/abi.rs"));
/// The library's identity: 64 hex digits, fixed at build time.
const IDENTITY: &str = include_str!(concat!(env!("OUT_DIR"), "/identity.txt"));
// The data documents the library holds, compiled in from its `facts` folder at its build (`DOCUMENTS`).
include!(concat!(env!("OUT_DIR"), "/documents.rs"));

/// The header trees the library embeds, from the folders its build names.
mod trees {
    include!(concat!(env!("OUT_DIR"), "/trees.rs"));
}
/// The name, in the tool table, of the host C++ compiler: the compiler of the host units and of the raise.
const HOST_COMPILER: &str = "compiler";
/// The library's own tool table: how its tools are found, probed and limited.
const TOOL_TABLE: &str = include_str!("../facts/tools.json");

/// `toolkit` with what only this backend states: the library identity every slot key begins with, the host probe of the machine
/// answer, the processor identity a witness key carries and the grammar that tells the compiler family from its predefined macros.
#[must_use]
pub fn register(toolkit: Toolkit) -> Toolkit {
    toolkit
        .with_library(IDENTITY)
        .with_identity(identity::machine_identity)
        .with_probe(host::SECTION, host::probe)
        // read from the tool's output; no image is read, and every output is read
        .with_grammar("gcc_family", |macros, _| {
            Ok(compiler_family::gcc_family(macros))
        })
        .with_grammar("stack_usage", toolkit::stack_usage::grammar)
}

/// The backend of this library.
#[derive(Default)]
pub struct Cpu;

impl Backend for Cpu {
    type Probe = host_state::Probe;
    type Stated = host_state::Stated;
    fn name(&self) -> &'static CStr {
        c"cpu"
    }
    fn target_id(&self) -> &'static str {
        "host"
    }
    fn probe(&self) -> host_state::Probe {
        host_state::probe()
    }
    fn read_stated(&self, record: &Json) -> Result<host_state::Stated, Failed> {
        host_state::read_stated(record)
    }
    fn abi(&self) -> u32 {
        ABI
    }
    fn identity(&self) -> &'static str {
        IDENTITY
    }
    fn format(&self) -> &'static str {
        "host"
    }
    fn reserved_names_from_unit_includes(&self) -> bool {
        true
    }
    fn documents(&self) -> &'static [(&'static str, &'static str)] {
        DOCUMENTS
    }
    fn settings(&self, docs: &CardSet) -> Result<Vec<(String, SettingKind)>, Refusal> {
        declared_settings(docs, "build.json")
    }
    fn option_names(&self) -> &'static [&'static str] {
        &["profile"]
    }
    fn machine(
        &self,
        cards: &CardSet,
        compiler: &str,
        probe: &host_state::Probe,
        stated: &host_state::Stated,
    ) -> Result<Json, Failed> {
        host_facts::host_machine(cards, compiler, probe, stated)
    }
    fn cards(
        &self,
        docs: &CardSet,
        request: &KernelRequest,
    ) -> Result<Box<dyn TargetCards>, Refusal> {
        let box_lanes_max = request.build_writers()?.own_box_lanes_max;
        card::HostCards::of_docs(docs, box_lanes_max)
            .map(|cards| Box::new(cards) as Box<dyn TargetCards>)
    }
    fn opt_levels(&self, cards: &CardSet) -> Result<Vec<String>, Failed> {
        host_facts::opt_levels(cards)
    }
    fn default_opt_level(&self, cards: &CardSet) -> Result<String, Failed> {
        host_facts::default_opt_level(cards)
    }
    fn env_option_asks(&self) -> &'static [(&'static str, &'static str)] {
        &[("profile", "host_profile")]
    }
    fn machine_ask(&self, _options: &Json) -> Vec<(String, Json)> {
        vec![(host::SECTION.to_string(), Json::Bool(true))]
    }
    fn default_options(
        &self,
        cards: &CardSet,
        toolkit: &Toolkit,
        options: &Json,
    ) -> Result<Vec<(String, Json)>, toolkit::Refusal> {
        unit_build::default_options(cards, toolkit, options)
    }
    fn stated_extras(&self, asked: &Json) -> Result<Vec<(String, Json)>, toolkit::Refusal> {
        unit_build::stated_extras(asked)
    }
    fn stated_machine(&self, _cards: &CardSet, machine: &Json) -> Result<(String, String), Failed> {
        unit_build::stated_machine(machine)
    }
    fn build_unit(
        &self,
        req: &Json,
        machine: &Json,
        root: &std::path::Path,
    ) -> Result<String, toolkit::Refusal> {
        unit_build::build_unit(req, machine, root)
    }
    fn link(
        &self,
        parts: &str,
        set_text: &str,
        name: &str,
        root: &std::path::Path,
    ) -> Result<String, toolkit::Refusal> {
        unit_build::link(parts, set_text, name, root)
    }
    fn host_compiler(&self) -> Option<&'static str> {
        Some(HOST_COMPILER)
    }
    fn raise(&self, request: &str) -> Result<String, toolkit::Refusal> {
        raise::raise(self.toolkit()?, HOST_COMPILER, request)
    }
    fn toolkit(&self) -> Result<&'static Toolkit, toolkit::Refusal> {
        /// The tool side, made on first use from the table, the trees and the process environment.
        static TOOLKIT: OnceLock<Result<Toolkit, toolkit::Refusal>> = OnceLock::new();
        TOOLKIT
            .get_or_init(|| Toolkit::new(TOOL_TABLE, trees::TREES, Env::process()).map(register))
            .as_ref()
            .map_err(Clone::clone)
    }
    fn writer(&self) -> Writer {
        Writer::of(writer_host::door::aw_wing_host())
    }
    #[allow(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "the lowering hands only the live context it holds, or none, which the door refuses"
    )]
    fn interchanged_loops(ctx: *mut Ctx, walk: u32) -> Result<Vec<u32>, Refusal> {
        // SAFETY: `ctx` is the live context the lowering holds; `buf` holds `cap` elements and `n` is valid for one write.
        let ask = |buf: *mut u32, cap: usize, n: &mut usize| unsafe {
            raptor_wings::rw_cpu_interchanged_loops(ctx, walk, UNROLL_LIMIT, buf, cap, n)
        };
        let mut n = 0usize;
        match ask(std::ptr::null_mut(), 0, &mut n) {
            RX_OK => return Ok(vec![]),
            RX_TRUNC => {}
            status => return Err(door_refusal(ctx, "interchanged loops", status)),
        }
        let mut loops = vec![0u32; n];
        let status = ask(loops.as_mut_ptr(), n, &mut n);
        if status != RX_OK {
            return Err(door_refusal(ctx, "interchanged loops", status));
        }
        loops.truncate(n);
        Ok(loops)
    }
}

/// The documents of the library, for the tests that read what they state.
#[cfg(test)]
mod testing {
    /// The text of the document `name`.
    pub fn text(name: &str) -> &'static str {
        super::DOCUMENTS
            .iter()
            .find_map(|(held, text)| (*held == name).then_some(*text))
            .unwrap_or_else(|| panic!("the library holds no document {name}"))
    }
}

/// The entry table of the library.
pub fn table() -> &'static ObTable {
    /// The table, made on first use.
    static TABLE: OnceLock<ObTable> = OnceLock::new();
    TABLE.get_or_init(door_table::<Cpu>)
}

#[cfg(test)]
mod tests {
    //! The host row of the manifest names its object by the vocabulary of a bundle manifest's formats.
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use toolkit::{ProbeAnswer, ProbeInput};

    /// A bundle manifest's formats are `ptx`, `cubin`, `fatbin` and `host`; its reader refuses any other word, so the
    /// host target's format, in the library and in the manifest beside it, is `host`.
    #[test]
    fn the_host_format_is_the_bundle_manifest_word() {
        assert_eq!(Cpu.format(), "host");
        let manifest = include_str!("../aerie.json");
        assert!(
            manifest.contains("\"format\": \"host\""),
            "aerie.json states another format word"
        );
    }

    /// Oracle: a probe counted under the host section's name. The default profile is read from the tools alone, so the machine ask
    /// that follows is the one run of the ask: the host probe of a machine answer is not run to find a default.
    #[test]
    fn the_default_options_are_found_without_a_machine_run() {
        static RUNS: AtomicUsize = AtomicUsize::new(0);
        #[allow(clippy::unnecessary_wraps, reason = "the signature of a probe")]
        fn counted(_: &ProbeInput<'_>) -> Result<ProbeAnswer, toolkit::Refusal> {
            RUNS.fetch_add(1, Ordering::Relaxed);
            Ok(ProbeAnswer {
                facts: codec::json::J::Obj(vec![].into()),
                blocked: None,
            })
        }
        let toolkit = Toolkit::new(TOOL_TABLE, trees::TREES, Env::process())
            .map(register)
            .unwrap()
            .with_probe(host::SECTION, counted);
        if toolkit.found().unwrap().contains("\"tools_absent\":null") {
            let cards = CardSet::new(DOCUMENTS);
            let added = unit_build::default_options(&cards, &toolkit, &Json::Obj(vec![])).unwrap();
            assert_eq!(
                added.len(),
                1,
                "a machine with a compiler defaults the profile"
            );
            assert_eq!(RUNS.load(Ordering::Relaxed), 0);
        }
    }

    /// Oracle: the toolkit's own answer for a machine with no compiler (`tools_absent` is a text); the ask for the default options
    /// of such a machine is answered with none, where it used to be refused as a bad request.
    #[test]
    fn a_machine_without_a_compiler_gets_no_default_options_and_no_refusal() {
        let env = Env::from_pairs(&[("PATH", "/no-such-folder-for-the-test")]);
        let toolkit = Toolkit::new(TOOL_TABLE, trees::TREES, env)
            .map(register)
            .unwrap();
        let cards = CardSet::new(DOCUMENTS);
        let added = unit_build::default_options(&cards, &toolkit, &Json::Obj(vec![]));
        assert_eq!(added.unwrap(), vec![]);
    }
}
