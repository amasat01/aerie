# Door additions for the tool side (crate `components/toolkit`)

Authority: handover to the lead | Consumed by: the lead, when wiring the toolkit into each AERIE after the split | Archive condition: the four
entries are in `aerie.h`, the loader, the binding and both AERIEs, and the gate is green.

The call shapes a CALLER uses are those of `contract/aerie.h` (the caller states a target, options, a level and a cache root, and hands the machine answer back as given); the requests described below are what the library composes from them for the toolkit. The engine is `toolkit::Toolkit` (crate `components/toolkit`, dependency `rcore` only, which is already in the tree). An AERIE makes
one `Toolkit` from its tool table (JSON), its embedded header trees and the process environment, and its four door entries call
`machine`, `build`, `link` and `state` on it. Every difference between AERIEs is in the three inputs.

## 1. C declarations (header `aerie.h`)

Four members of `ob_table` write a reply, each returning its status and writing the reply through its last argument (the reply
protocol of `aerie.h`); the library keeps nothing of a call:

```c
    int32_t (*machine)(const char*, ob_reply*);
    int32_t (*build)(const char*, size_t, const char*, ob_reply*);
    int32_t (*link)(const char*, size_t, const char*, size_t, const char*, const char*, ob_reply*);
    int32_t (*state)(const char*, ob_reply*);
```

and four loader functions. Each returns the call's status and sets `*out` to an answer the caller frees with `ob_answer_free`
(JSON in and out); a refusal is the answer's text, `<step>: <message>`, its code one of `aerie.h`'s, the kind name of the tool side's
refusal:

```c
/* The machine the AERIE's tools run on. ask is JSON: {"key_terms": [text...], "host": bool, "root": <store root>?, "device_arch":
   <pin>?, "reserved_names": {"prelude": <the unit's include block>}?, "witnesses": [<witness>...]?}. key_terms are the texts the key
   must cover beyond what the machine states (the AERIE's facts identity and flags); host asks for the host's own facts
   (architecture, vector instruction set, cache sizes, a processor digest); root is the store root, needed by the facts that serve a header
   tree or keep a verdict (reserved_names, witnesses); device_arch is a pin. A witness is {"name", "source", "source_suffix"?,
   "compile": [argv template], "link": [argv template], "exit_verdicts": {"<exit code>": "<verdict word>"}, "timeout": seconds}.
   Answer: {"key": <opaque>, "stated": {"tools": {name: {"path", "identity", <probe facts>}}, "headers": {tree: digest}, "host":
   {...}?, "runtime": {"library", "version", "archs"}? (when a runtime compile library stands in for a tool), "device": {"arch",
   "why", "gpu_arch", "driver_release", "driver_encoded", "toolkit_archs"}? (when the table has a device member), "reserved_names":
   [sorted names]? (when asked and every tool is found), "witnesses": {name: {"verdict": word | "unrun", "why"?, "hit"}}? (when
   asked and every tool is found)}, "tools_absent": null | "<reason that names every missing tool, the rules tried in order and how
   to fix it>"}. The machine is ALWAYS stated: a missing tool is not another answer shape. The tools found, the header digests, the
   host facts and the device policy (with the fallback arch when the toolkit's archs are unknown) are stated; emitting source needs
   no compiler. ob_build, ob_link and the witnesses refuse with the name tool_absent and the same reason when a tool they need is
   missing. A pin the toolkit cannot serve, a reserved-name
   preprocess that fails and a missing root are refusals. */
int32_t ob_machine(ob_backend* lib, const char* ask, ob_answer** out);

/* Builds one unit: runs the AERIE's tool on the text under the instructions the request states, through the store under root (a
   folder; created when missing). unit is JSON (section 3). Answer: {"files": {"output": <path>}, "key": <hex>, "hit": bool,
   "figures": {...}, "report": {"argv": [...], "seconds": n, "elf": bool}}. A
   second call for the same unit on the same machine runs no tool and answers "hit": true. */
int32_t ob_build(
    ob_backend* lib, const char* unit, size_t unit_len, const char* root, ob_answer** out);

/* Links the library of a set: parts is a JSON list of the answers of ob_build, in order; answer is the merged answer of the set's
   kernels, from which the library makes the set text (a unit request, section 3, compiled with its own template and linked last);
   each entry of the request's "images" ({"image": <path>, "symbol", "size_symbol"}) is assembled into an object by the library's
   "embed" recipe and linked too. name is the library's file name. Answer: {"library": <path>, "key": <hex>, "hit": bool,
   "report": {"argv": [...], "seconds": n}}. */
int32_t ob_link(ob_backend* lib, const char* parts, size_t parts_len, const char* answer,
    size_t answer_len, const char* name, const char* root, ob_answer** out);

/* The counters {"hits", "misses", "tool_runs"} of this process under root. */
int32_t ob_state(ob_backend* lib, const char* root, ob_answer** out);
```

The set text of a link is made by the library from the merged answer it is given (`ob_link`'s `answer`), then compiled and cached
like any unit.

`loader.c`: each function enters the backend (a NULL or closed one is refused by name), calls the table member with a prepared
reply and answers from it, checking the reply first; `ob_machine` and `ob_state` take NUL-terminated text, `ob_build` and `ob_link`
a length with the JSON because the request carries source text. The binding's generator adds the four names to its list, as for the
existing `ob_*` functions.

## 2. Glue in each AERIE (`src/lib.rs`, the same text in both)

The backend states its tool side through `Backend::toolkit`, made once from its tool table, its embedded header trees and the process
environment; the failure to make it (a table that does not parse) is the answer of every call, since `Refusal` is `Clone`:

```rust
mod trees { include!(concat!(env!("OUT_DIR"), "/trees.rs")); }   // pub const TREES, from build.rs (section 4)
const TOOL_TABLE: &str = include_str!("../facts/tools.json");    // the AERIE's own table (section 5)

fn toolkit(&self) -> Result<&'static Toolkit, toolkit::Refusal> {
    static TOOLKIT: OnceLock<Result<Toolkit, toolkit::Refusal>> = OnceLock::new();
    TOOLKIT
        .get_or_init(|| Toolkit::new(TOOL_TABLE, trees::TREES, Env::process()))
        .as_ref()
        .map_err(Clone::clone)
}
```

The table's four members (`machine`, `build`, `link`, `state`) are the generic ones of `components/lowering/src/door.rs`: each runs
its call on the backend's toolkit inside `guarded`, which catches a panic, writes the reply once and returns the status (a tool-side
refusal is `RX_REFUSED` with its kind as the code, a malformed request `RX_BADARG`).

## 3. The unit request (`ob_build`) and the places a template may use

JSON members: `name` (names the files), `text`, `template` (the argv, as the facts state it), `lists` ({"{defines}": [..]}: a list
place that is a whole element of the template stands for one element per item), `extra` (appended after the template), `key_terms`
(texts the key covers: target, mode, profile, optimisation level, C library, processor digest; the library's answers state them),
`keep_source` (publish the source text beside the output; the answer's `files.source`), `source_suffix` (default `.cpp`), `output_suffix` (default `.o`), `figures` (the grammar of the figures to read from the tool's
output; the grammars a backend registers are the ones that exist), `places` ({"{include:facts}": "<text>"} for a place the AERIE fills itself),
`as` ({"compiler": "host_compiler"}: the place `{compiler}` is the tool the table calls `host_compiler`; a link of a device AERIE
needs it), and `runtime` ({"options": [text with places...], "target": <image kind>, "headers": [tree names]}): the in-process compile used when the machine has no offline compiler (`stated.runtime` present); the unit's `template` is used when the tool exists. `figures` also knows `image_resources`: the register and frame figures read off an ELF image (no tool, no device).

Places: `{<tool>}` for each tool of the table, `{source}`, `{output}` / `{object}`, `{depfile}`, `{include:<tree>}` (the served folder
of the embedded tree of that name) and the request's own. A place nobody fills is refused by name (`bad_request`). The key covers the
text, the template as given, the lists, the extras, the key terms, the identity of each tool the template names and the digest of
each tree it includes; it does not cover the paths the argv is filled with.

The header shape of the facts maps to trees: `roots` -> two trees named `aether` and `eagle`; `served` -> one tree named `served`;
`{include:facts}` -> a tree named `facts`; `{include:door}` -> a tree named `door`. The AERIE embeds the trees its templates name.

## 4. Embedding the trees (`build.rs` of each AERIE)

```toml
[build-dependencies]
toolkit = { path = "../toolkit" }          # components/toolkit
```

```rust
fn main() {
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    // `stated` is the library's `inputs.txt`, read over the folder that holds the checkouts side by side (`root`)
    let pruned = toolkit::prune::prune(&stated, root, &out.join("headers")).unwrap_or_else(|e| panic!("{e}"));
    toolkit::embed::write_table(
        &[("aether", pruned.aether), ("eagle", pruned.eagle)],
        &out.join("trees.rs"),
    ).unwrap_or_else(|e| panic!("{e}"));
}
```

The environment variables name the folders at ITS build; the build refuses by name when one is unset. The generated source holds
the bytes (`include_bytes!`); a served tree is written once under `<root>/headers/<digest>` and the digest is a key term.

## 5. The tool table (`facts/tools.json` of each AERIE; data only)

`{"passed_variables": [names], "tools": {name: {"rules": [...], "fix": "<how to put the tool in place>", "identity_args": ["--version"], "probes": [...]}},
"process_env": {...}, "limits": {...}}`; tools are found in the table's order and a tool may use an earlier one.

- `passed_variables`: the variables of the process that the tools are given, in the order of the key. Every other variable is left
  out; each of these, set or unset, is a term of the key of what a tool makes, so an empty value and an absent variable are two terms.
  The member is required; a table without it is refused by name. The toolkit holds no list of its own.
- Rules, tried in order: `{"env": "VAR", "required": bool, "first_word": bool}` (required: an explicit override, refuses when it does
  not resolve; first_word: the first word of the value, as `$CXX` is), `{"path": "name"}` (on `PATH`), `{"env_flag": {"var", "flags":
  [...]}}` (the value after a flag inside a variable that holds flags), `{"tool": "other"}`; any rule may add `"dir_child": "g++"`
  (a folder resolves to that file inside it).
- Probes: `{"name", "args", "after": "<marker>", "as": "version" | "int_list" | <a grammar a backend registered>}`; the answers are stated beside the
  tool's `path` and `identity`. A registered grammar reads a probe's output and states what it reads.
- `process_env`: `strip_flags` {vars, flags}, `remove` [vars], `path_prepend` [tools], `root_of` {VAR: tool} (the folder above the
  tool's folder).
- `limits`: `address_cap`, `source_budget`, `timeout`, each `{"env": "VAR", "default": n}`; 0 disables. Without the member the
  defaults are 12 GiB, 8 MiB and 1800 s, and no variable is read.

Each backend's own `facts/tools.json` is the worked example of a table: its compiler rules, probes, limits and process environment.

## 6. The device, reserved-name, witness and runtime members of the table

```
"device": {
  "driver": {"libraries": [names tried in order], "calls": {"init", "version", "device_by_ordinal", "attribute"},
             "version_decode": [major divisor, minor divisor], "attributes": {"major": <n>, "minor": <n>}, "arch_format": "sm_{major}{minor}"},
  "arch":   {"pin_env": "VAR", "fallback": "compute_61", "portable_min": 60, "toolkit": {"tool": "compiler", "probe": "archs"}}},
"reserved_names": {"tool": "compiler", "args": [argv after the tool: places {source}, {include:<tree>}], "system_headers": [names]},
"runtime_compile": {"replaces": "compiler", "libraries": [names], "library_folders": [patterns read beside the backend library, `..` up and `*` every sub-folder: tried first, in order, before the loader], "install_hint": "<text the refusal ends with>", "ok_status": 0, "force": {"env": "VAR", "tool": <word>, "runtime": <word>},
  "calls": {"version", "arch_count", "arch_list", "create", "compile", "log_size", "log", "destroy",
            "images": {<kind>: {"size": fn, "get": fn, "text": bool}}}}
```
- Driver call signatures are fixed by the mechanism: `init(unsigned)`, `version(int*)`, `device_by_ordinal(int*, int)`,
  `attribute(int*, int attribute, int device)`, all returning `int` (0 = success). The arch is the pin of the ask, else the
  pin in `pin_env`, else the running GPU (device 0, read by ordinal: no context is made or asked for); with none, the first
  toolkit arch at least `portable_min` as a virtual `compute_<n>` (or `fallback` when the toolkit's archs are unknown). An
  arch above the toolkit's highest is that highest, virtual; below its lowest is refused naming who asked. The toolkit's archs
  come from the runtime library when it is in use, else from the probe named in `device.arch.toolkit`.
- Runtime call signatures: `create(program*, source, name, header count, header texts, header names)`, `compile(program, option
  count, options)`, `log_size(program, size_t*)`, `log(program, char*)`, image `size(program, size_t*)` and `get(program, char*)`,
  `destroy(program*)`, `version(int*, int*)`, `arch_count(int*)`, `arch_list(int*)`; headers are the files of the trees the request
  names. A tool replaced by the runtime library is not listed in `stated.tools`; a build whose request has a `runtime` member then
  compiles in process, through the same store and key, with no address-space cap or timeout (it is in this process).
  `force.env` lets one variable choose: its value equal to `tool` never uses the library, equal to `runtime` never looks for the
  tool, any other value is refused.
- The flag variables of the environment (`env_flag` rules and `process_env.strip_flags`) are read as a POSIX shell reads them: white
  space separates, single quotes keep everything, double quotes keep everything but `\"` and `\\`, a backslash outside quotes escapes
  the next character; an unclosed quote means no value.

Each backend's own `facts/tools.json` carries its driver, architecture, runtime-compile, reserved-name and witness members.

## 6b. The cap on tool processes

At most N tool processes run at once under one store root, across threads and processes (a held `flock` on one of N files under
`<root>/jobs`; a dead process frees its slot). N is the request's `jobs` member (build and link requests), else the table's
`limits.jobs` (`{"env": "HAWK_COMPILE_JOBS", "default": 2}`), else 2; 0 lifts the cap. The cap applies to builds, links and image
assembly, not to the probes of `machine`.

## 7. Not in the toolkit

- The zig-wheel compiler fallback is a Python package and is not ported; the `tools_absent` reason names every compiler tried in order.
- The reserved names and the verdicts are kept in this process (reserved names) or in the store under the root (witnesses); the
  reserved names are not persisted across processes.
- The real runtime compile and driver libraries are not on the machine this was written on: the mechanism is proven against fake
  libraries with the same C entry points; the real libraries are proven on the Linux machine.
