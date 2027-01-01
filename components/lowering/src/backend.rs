//! What a backend library states about itself: the one thing the door and the lowering ask of it. The trait is implemented by
//! the AERIE crates; this crate never names one, so no branch on the backend exists here.
use crate::facts::{CardSet, Failed};
use crate::lower::card::{SettingKind, TargetCards};
use crate::lower::request::KernelRequest;
use aether_contract::json::Json;
use aether_contract::refuse::{Refusal, RefusalKind};
use raptor_ir::record::Ctx;
use std::ffi::CStr;
use std::path::Path;
use toolkit::Toolkit;

pub use crate::writer_core::Writer;

/// The refusal of a raise by the library `library`, which does not raise: `raiser` is the library that raises, whose raised kernels
/// every library builds.
#[must_use]
pub fn not_raising(library: &CStr, raiser: &str) -> toolkit::Refusal {
    toolkit::Refusal::bad(format!(
        "the library {} does not raise C++ kernels: the {raiser} library raises them, and every library builds a kernel it raised",
        library.to_string_lossy()
    ))
}

/// A backend's answer to which top-level loops of a walk of a context its target runs interchanged
/// ([`Backend::interchanged_loops`]).
pub type InterchangedLoops = fn(*mut Ctx, u32) -> Result<Vec<u32>, Refusal>;

/// A backend library: the one target it serves, its data documents, its machine facts and its writer.
pub trait Backend: Default + Sync + 'static {
    /// What the running machine reports to this backend's facts: its own record, read by [`Backend::probe`].
    type Probe;
    /// The machine a caller states for a build that is not for the machine running, as this backend reads it from the record of
    /// [`Backend::read_stated`].
    type Stated;
    /// The library's name, as the entry table states it.
    fn name(&self) -> &'static CStr;
    /// The abi number of the entry table, read from the door's header when the library is built.
    fn abi(&self) -> u32;
    /// The library's identity: 64 hex digits, fixed when the library is built.
    fn identity(&self) -> &'static str;
    /// The id of the target the library serves: the name a facts question, a machine ask and a refusal use for it, and the key
    /// of its records.
    fn target_id(&self) -> &'static str;
    /// Asks the running machine for what the backend's facts start from.
    fn probe(&self) -> Self::Probe;
    /// The stated machine of the record a caller states (a record that states `cards` is refused before this): a member outside the
    /// ones this backend reads and a value of the wrong kind are refused by name.
    ///
    /// # Errors
    /// Refuses a record this backend cannot read.
    fn read_stated(&self, record: &Json) -> Result<Self::Stated, Failed>;
    /// The data documents the library holds, compiled into it: each a file name and its text.
    fn documents(&self) -> &'static [(&'static str, &'static str)];
    /// The build setting keys the library's card documents declare, each with the kind the card states for it. A key a request states
    /// that is not listed is reset to its default before any card is built.
    ///
    /// # Errors
    /// Refuses a card document that states no valid `settings`.
    fn settings(&self, docs: &CardSet) -> Result<Vec<(String, SettingKind)>, Refusal>;
    /// The keys of the options a caller may state for this target (`options` of a machine ask); any other key is refused by name.
    fn option_names(&self) -> &'static [&'static str] {
        &[]
    }
    /// The counters of the library's stores (`stats`) or their reset (`reset`) under the cache `root`: the tool side's, unless the
    /// library keeps more state of its own.
    fn state(&self, op: &str, root: &std::path::Path) -> Result<String, toolkit::Refusal> {
        self.toolkit()?.state(op, root)
    }
    /// The machine record of the target for a compiler identity, from the library's own documents.
    fn machine(
        &self,
        cards: &CardSet,
        compiler: &str,
        probe: &Self::Probe,
        stated: &Self::Stated,
    ) -> Result<Json, Failed>;
    /// The cards of the target the library serves, read from its documents `docs` for `request`.
    ///
    /// # Errors
    /// Refuses a document that does not match its schema and a request the cards do not allow.
    fn cards(
        &self,
        docs: &CardSet,
        request: &KernelRequest,
    ) -> Result<Box<dyn TargetCards>, Refusal>;
    /// The optimisation levels the library's documents list.
    ///
    /// # Errors
    /// Refuses a document that does not list them.
    fn opt_levels(&self, cards: &CardSet) -> Result<Vec<String>, Failed>;
    /// The optimisation level a build gets when none is asked, from the library's documents.
    ///
    /// # Errors
    /// Refuses a document that does not state it.
    fn default_opt_level(&self, cards: &CardSet) -> Result<String, Failed>;
    /// The options the environment can fill when an ask states none: each is the option's name and the name of the ask of the tool
    /// table whose variable holds its value.
    fn env_option_asks(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }
    /// The members the library adds to the toolkit's machine ask: the ask names the probes it registered call for, and the facts
    /// the options pin.
    fn machine_ask(&self, _options: &Json) -> Vec<(String, Json)> {
        vec![]
    }
    /// The options a build gets when it states none, from the documents and, where the default depends on the machine, from the
    /// tools the toolkit finds (`Toolkit::found`), given the `options` the ask states.
    ///
    /// # Errors
    /// Refuses a machine or a document the default cannot be read from.
    fn default_options(
        &self,
        _cards: &CardSet,
        _toolkit: &Toolkit,
        _options: &Json,
    ) -> Result<Vec<(String, Json)>, toolkit::Refusal> {
        Ok(vec![])
    }
    /// The members the library adds to the `stated` record of its machine answer for what the build `asked`.
    ///
    /// # Errors
    /// Refuses an ask the library's documents cannot answer.
    fn stated_extras(&self, _asked: &Json) -> Result<Vec<(String, Json)>, toolkit::Refusal> {
        Ok(vec![])
    }
    /// The compiler identity and the stated machine (the JSON `read_stated` reads) that a machine answer of this library
    /// stands for.
    ///
    /// # Errors
    /// Refuses a machine answer that states nothing usable.
    fn stated_machine(&self, cards: &CardSet, machine: &Json) -> Result<(String, String), Failed>;
    /// States in the lowering request `parts` what the library's machine answer `own` and its facts `answer` add, and refuses what the
    /// machine cannot run.
    ///
    /// # Errors
    /// Refuses a request the machine cannot serve.
    fn with_facts_request(
        &self,
        _own: &Json,
        _answer: &str,
        _parts: &mut Vec<(String, Json)>,
    ) -> Result<(), Refusal> {
        Ok(())
    }
    /// Builds one unit: `req` is `{"name", "text", "machine", "defines"?}`; the answer is the build answer text (`artifact`, `source`,
    /// `format`, `key`, `hit`, `seconds`, `files`, `figures`, `report`, `link_recipe`).
    ///
    /// # Errors
    /// Refuses a machine without the facts the build needs, and what the tool side refuses.
    fn build_unit(
        &self,
        req: &Json,
        machine: &Json,
        root: &Path,
    ) -> Result<String, toolkit::Refusal>;
    /// Links the library `name` of a set from the build answers `parts` and the text of the set.
    ///
    /// # Errors
    /// Refuses parts the library cannot link, and what the tool side refuses.
    fn link(
        &self,
        parts: &str,
        set_text: &str,
        name: &str,
        root: &Path,
    ) -> Result<String, toolkit::Refusal>;
    /// The word a build answer uses for the format of what the library builds.
    fn format(&self) -> &'static str;
    /// Whether the include lines every unit of the library's writer starts with (`unit_includes` of its writer record) declare
    /// names a unit must not take, which the preprocess for the reserved names then starts from; false for a library that has no
    /// such names.
    fn reserved_names_from_unit_includes(&self) -> bool {
        false
    }
    /// The name, in the tool table, of the host C++ compiler the library's facts state; none for a library whose facts state none.
    fn host_compiler(&self) -> Option<&'static str> {
        None
    }
    /// Raises the C++ kernels of `request` (the raise request, JSON) into the IR and answers the raised documents. The IR names no
    /// target, so one library raises for every backend and every other library refuses by naming it ([`not_raising`]).
    ///
    /// # Errors
    /// The library's refusal of the request, or of the raise as a whole.
    fn raise(&self, request: &str) -> Result<String, toolkit::Refusal>;
    /// The writer of the library, as the writer door hands it out.
    fn writer(&self) -> Writer;
    /// The top-level loops of the walk `walk` of `ctx` that the target runs interchanged across samples (the sample loop inside each
    /// trip), in walk order. A kernel with such a loop has its wide values placed in scratch planes. The default is the empty
    /// answer: a target whose writer interchanges no loop has none, and its wide values are never placed for the samples' sake.
    ///
    /// # Errors
    /// The IR door's refusal of the analysis.
    fn interchanged_loops(ctx: *mut Ctx, walk: u32) -> Result<Vec<u32>, Refusal>
    where
        Self: Sized,
    {
        let _ = (ctx, walk);
        Ok(vec![])
    }
    /// Whether the library's runtime makes the per-sample scratch planes of a unit that holds a value above the fold threshold and
    /// binds them: a library that states false has nothing held, and its units keep every value as a local of the text. The default
    /// is true, the runtime door's own.
    fn makes_scratch_planes(&self) -> bool {
        true
    }
    /// The form of the artifact the library builds for the request, as its own word (the word the request's `image_format` and the
    /// answer's `device_image_format` carry); none when the request is for no target that builds one. The base carries the word and
    /// never reads it.
    ///
    /// # Errors
    /// Refuses a request whose target needs a form it does not state, and a form the library does not build.
    fn artifact_form(&self, request: &KernelRequest) -> Result<Option<String>, Refusal> {
        let _ = request;
        Ok(None)
    }
    /// The tool side of the library: its tool table and embedded header trees, made once; the one failure to make it (a table that
    /// does not parse) is the answer of every call.
    fn toolkit(&self) -> Result<&'static Toolkit, toolkit::Refusal>;
}

/// The refusal of a target the library does not serve.
pub fn unserved<B: Backend>(backend: &B, asked: &str) -> Refusal {
    Refusal {
        kind: RefusalKind::BadRequest,
        reason: format!(
            "the library {} serves the target {}, not {asked}",
            backend.name().to_string_lossy(),
            backend.target_id()
        ),
    }
}
