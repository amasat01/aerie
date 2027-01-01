//! The c AERIE: the library that lowers kernels to freestanding C99 for an embedded build. It serves the `embedded-c` target alone: a unit
//! is a source, a header and a report, checked with the machine's C compiler and never linked. The `door` package beside it exports
//! the entry table every AERIE hands out as the one symbol, `aerie_v1`.
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
use aerie_lowering::aerie_h::ObTable;
use aerie_lowering::backend::{not_raising, Backend, Writer};
use aerie_lowering::door::table as door_table;
use aerie_lowering::facts::{stated_closed, stated_text, CardSet, Failed};
use aerie_lowering::lower::card::{declared_settings, SettingKind, TargetCards};
use aerie_lowering::lower::request::KernelRequest;
use aether_contract::json::Json;
use aether_contract::refuse::Refusal;
use std::ffi::CStr;
use std::sync::OnceLock;
use toolkit::{Env, Toolkit};

/// The `hawk_version` member of a report: the library's own generator stamp.
pub(crate) const GENERATOR: &str = writer_c::c::GENERATOR;

mod c_facts;
mod card;
mod unit_build;

/// The table's abi number, read from contract/aerie.h by the build script (the one source of it).
const ABI: u32 = include!(concat!(env!("OUT_DIR"), "/abi.rs"));
/// The library's identity: 64 hex digits, fixed at build time.
const IDENTITY: &str = include_str!(concat!(env!("OUT_DIR"), "/identity.txt"));
// The data documents the library holds, compiled in from its `facts` folder at its build (`DOCUMENTS`).
include!(concat!(env!("OUT_DIR"), "/documents.rs"));
/// The id of the one target this library serves: the canonical spelling of the request its manifest states.
const TARGET: &str = include_str!(concat!(env!("OUT_DIR"), "/target.txt"));
/// The library's own tool table: how its compiler is found, probed and limited.
const TOOL_TABLE: &str = include_str!("../facts/tools.json");

/// What the running machine reports to this backend's facts: nothing, a C unit is not for a processor.
pub struct Probe;

/// The machine a caller states: only the optimisation level of the check compile.
#[derive(Default)]
pub struct Stated {
    /// The optimisation level of the check compile (`O0` to `O3`), in place of the default.
    pub opt_level: Option<String>,
}

/// The backend of this library.
#[derive(Default)]
pub struct CBackend;

impl Backend for CBackend {
    type Probe = Probe;
    type Stated = Stated;
    /// The machine name: the stem of the library's file and its entry point, as its manifest states it. A user reads
    /// `embedded-c` (`aerie_manifest::target::shown`), which the refusals of this library print.
    fn name(&self) -> &'static CStr {
        c"embedded_c"
    }
    fn target_id(&self) -> &'static str {
        TARGET
    }
    fn probe(&self) -> Probe {
        Probe
    }
    fn read_stated(&self, record: &Json) -> Result<Stated, Failed> {
        stated_closed(record, &["opt_level"])?;
        Ok(Stated {
            opt_level: stated_text(record, "opt_level")?,
        })
    }
    fn option_names(&self) -> &'static [&'static str] {
        &["profile"]
    }
    fn abi(&self) -> u32 {
        ABI
    }
    fn identity(&self) -> &'static str {
        IDENTITY
    }
    fn format(&self) -> &'static str {
        "c"
    }
    fn documents(&self) -> &'static [(&'static str, &'static str)] {
        DOCUMENTS
    }
    fn settings(&self, docs: &CardSet) -> Result<Vec<(String, SettingKind)>, Refusal> {
        declared_settings(docs, "build.json")
    }
    fn machine(
        &self,
        cards: &CardSet,
        _compiler: &str,
        _probe: &Probe,
        stated: &Stated,
    ) -> Result<Json, Failed> {
        c_facts::c_machine(cards, stated)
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
        c_facts::opt_levels(cards)
    }
    fn default_opt_level(&self, cards: &CardSet) -> Result<String, Failed> {
        c_facts::default_opt_level(cards)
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
        _parts: &str,
        _set_text: &str,
        _name: &str,
        _root: &std::path::Path,
    ) -> Result<String, toolkit::Refusal> {
        Err(aerie_lowering::tool::refuse(
            "the c library makes source, not a library: a set of C units is not linked; compile the files it wrote",
        ))
    }
    fn toolkit(&self) -> Result<&'static Toolkit, toolkit::Refusal> {
        /// The tool side, made on first use from the table and the process environment, keyed by the library's identity.
        static TOOLKIT: OnceLock<Result<Toolkit, toolkit::Refusal>> = OnceLock::new();
        TOOLKIT
            .get_or_init(|| {
                Toolkit::new(TOOL_TABLE, &[], Env::process()).map(|t| t.with_library(IDENTITY))
            })
            .as_ref()
            .map_err(Clone::clone)
    }
    fn makes_scratch_planes(&self) -> bool {
        false
    }

    fn writer(&self) -> Writer {
        Writer::of(writer_c::door::aw_wing_c())
    }
    fn raise(&self, _request: &str) -> Result<String, toolkit::Refusal> {
        Err(not_raising(c"embedded-c", "cpu"))
    }
}

/// The entry table of the library.
pub fn table() -> &'static ObTable {
    /// The table, made on first use.
    static TABLE: OnceLock<ObTable> = OnceLock::new();
    TABLE.get_or_init(door_table::<CBackend>)
}

#[cfg(test)]
mod tests {
    //! The manifest row of the library names its object by the vocabulary of the entry kinds.
    use super::*;

    /// The manifest's format word and the library's are one word, the library's own.
    #[test]
    fn the_format_word_of_the_library_is_the_manifest_word() {
        assert_eq!(CBackend.format(), "c");
        assert!(include_str!("../aerie.json").contains("\"format\": \"c\""));
    }

    /// The one spelling a user reads and types is the id the library serves.
    #[test]
    fn the_target_is_embedded_c_with_a_dash() {
        assert_eq!(CBackend.target_id(), "embedded-c");
    }

    /// Oracle: the refusal names this library and the library that raises, before the request is read.
    #[test]
    fn a_raise_is_refused_naming_the_library_that_raises() {
        let why = CBackend.raise("not even JSON").unwrap_err();
        assert!(
            why.message.starts_with(
                "the library embedded-c does not raise C++ kernels: the cpu library raises them"
            ),
            "{why}"
        );
    }

    /// The variables this library's tools are given, in the order of the key.
    const PASSED: [&str; 16] = [
        "PATH",
        "DEVELOPER_DIR",
        "SDKROOT",
        "MACOSX_DEPLOYMENT_TARGET",
        "CPATH",
        "C_INCLUDE_PATH",
        "CPLUS_INCLUDE_PATH",
        "OBJC_INCLUDE_PATH",
        "LIBRARY_PATH",
        "COMPILER_PATH",
        "GCC_EXEC_PREFIX",
        "CCC_OVERRIDE_OPTIONS",
        "CCC_ADD_ARGS",
        "SOURCE_DATE_EPOCH",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
    ];

    /// Oracle: the list above, written out; the table states exactly it.
    #[test]
    fn the_shipped_table_states_the_variables_its_tools_are_given() {
        let table = toolkit::wire::parse("the shipped table", TOOL_TABLE).unwrap();
        let stated = toolkit::wire::texts(&table, "passed_variables", "the shipped table").unwrap();
        assert_eq!(stated, PASSED);
    }
}
