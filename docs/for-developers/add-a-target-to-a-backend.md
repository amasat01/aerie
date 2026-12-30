# Add a target to a backend

Each backend library serves exactly one target. So a new target is a new backend folder under
`backends/`, and this page walks through making one. The smallest backend of the repository,
`backends/embedded_c/`, is the model: every piece of code below is taken from it.

You need the build of [Build from source](build-from-source.md) working first.

## What a backend folder holds

```text
backends/<folder>/
  aerie.json        the manifest: the backend's name and its one target row
  Cargo.toml        the backend's crate, a library other crates can link
  build.rs          its build facts: identity, door number, facts, target id
  inputs.txt        every input the build reads
  facts/            the documents compiled into the library
  src/lib.rs        the Backend trait, implemented
  door/             the loadable library: exports the one symbol aerie_v1
```

The workspace lists `backends/*` and `backends/*/door` as members, and every script of `ci/` finds
a backend by its `aerie.json`. There is no list of backends to edit.

The folder's name, the manifest's `name` and the crate names go together. For a folder `my_c`:

| What | Name |
|---|---|
| Folder and manifest `name` | `my_c` |
| Backend crate (`Cargo.toml`) | package `aerie_my_c`, library `aerie_my_c_lib` |
| Door crate (`door/Cargo.toml`) | package `aerie_my_c_door`, library `aerie_my_c` |
| Built library | `libaerie_my_c.dylib` (macOS) or `libaerie_my_c.so` (Linux) |

`sh ci/dist.sh` builds the package `aerie_<name>_door` and copies the library `libaerie_<name>` it
makes, and the loader opens that file by the manifest's name, so these names are not a choice.

## 1. The manifest

Write one target row, as [What a library states](manifest-and-facts.md) describes:

```json
{
  "name": "my_c",
  "version": "@VERSION@",
  "targets": [
    {
      "request": "my-c",
      "about": "freestanding C source of a kernel",
      "entry": "source",
      "format": "c"
    }
  ]
}
```

The target id must be new: two backends that serve one id are refused when both are found.

## 2. The Backend trait

A backend is a type that implements the trait `Backend` of `components/lowering/src/backend.rs`.
The trait is the one thing the door and the lowering ask of a backend; the base crates never name
a backend. It starts like this (comments left out):

```rust
pub trait Backend: Default + Sync + 'static {
    type Probe;
    type Stated;
    fn name(&self) -> &'static CStr;
    fn abi(&self) -> u32;
    fn identity(&self) -> &'static str;
    fn target_id(&self) -> &'static str;
    fn probe(&self) -> Self::Probe;
    fn read_stated(&self, record: &Json) -> Result<Self::Stated, Failed>;
    fn documents(&self) -> &'static [(&'static str, &'static str)];
    // ...
}
```

These members have no default, so every backend writes them:

| Member | What it answers |
|---|---|
| `type Probe`, `probe` | What the running machine reports to the backend's facts. |
| `type Stated`, `read_stated` | The machine a caller states for a build that is not for the running machine; a member the backend does not read is refused by name. |
| `name`, `abi`, `identity` | The entry table's name, door number and identity. The last two come from the build script. |
| `target_id` | The one target the library serves. |
| `documents` | The facts documents compiled into the library. |
| `settings` | The build setting keys the backend's card declares. |
| `machine` | The machine record of the target for a compiler identity. |
| `cards` | The numbers of the target the lowering reads, from the documents, for one request. |
| `opt_levels`, `default_opt_level` | The optimisation levels the documents list, and the default. |
| `stated_machine` | The compiler identity and stated machine a machine answer stands for. |
| `build_unit` | Builds one unit through the backend's tool. |
| `link` | Links the library of a set of units. |
| `format` | The word of the manifest row's `format`. |
| `raise` | Raises C++ kernels into the IR. Only the cpu backend raises; the others refuse with `not_raising`. |
| `writer` | The writer that renders the backend's text. |
| `toolkit` | The tool side: the tool table and the embedded header trees. |

The other members have a default that fits a backend with nothing more to say (no options, no
extra machine asks, no interchanged loops). Read each one's comment in `backend.rs` before you
leave its default.

The writer is not in this repository. The text a unit is written in comes from a writer crate of
the sibling repository aether: the cpu backend uses `writer_host`, the cuda backend
`writer_device`, the embedded-c backend `writer_c`. A new kind of text is a new writer there.

This is how the embedded-c backend states its identity and its writer (from
`backends/embedded_c/src/lib.rs`):

```rust
/// The table's abi number, read from contract/aerie.h by the build script (the one source of it).
const ABI: u32 = include!(concat!(env!("OUT_DIR"), "/abi.rs"));
/// The library's identity: 64 hex digits, fixed at build time.
const IDENTITY: &str = include_str!(concat!(env!("OUT_DIR"), "/identity.txt"));
// The data documents the library holds, compiled in from its `facts` folder at its build (`DOCUMENTS`).
include!(concat!(env!("OUT_DIR"), "/documents.rs"));
/// The id of the one target this library serves: the canonical spelling of the request its manifest states.
const TARGET: &str = include_str!(concat!(env!("OUT_DIR"), "/target.txt"));
```

```rust
    fn writer(&self) -> Writer {
        Writer::of(writer_c::door::aw_wing_c())
    }
    fn raise(&self, _request: &str) -> Result<String, toolkit::Refusal> {
        Err(not_raising(c"embedded-c", "cpu"))
    }
```

The library hands out its entry table from the same file. `aerie_lowering::door::table` fills
every member of the C table for any `Backend`, so every library offers the same door:

```rust
/// The entry table of the library.
pub fn table() -> &'static ObTable {
    /// The table, made on first use.
    static TABLE: OnceLock<ObTable> = OnceLock::new();
    TABLE.get_or_init(door_table::<CBackend>)
}
```

## 3. The door crate

The door crate is a `cdylib` that exports the one symbol. It lives in its own crate so that no
crate that links the backend also defines the symbol. Its code, from
`backends/embedded_c/door/src/lib.rs`:

```rust
use aerie_lowering::aerie_h::ObTable;

#[no_mangle]
/// The one symbol of the library: the entry table.
pub extern "C" fn aerie_v1() -> *const ObTable {
    aerie_embedded_c_lib::table()
}
```

## 4. The build script and its inputs

`inputs.txt` lists everything the build reads, one input per line, each path taken from the folder
that holds the checkouts side by side. The library's identity is computed over exactly these
inputs, so list every crate the backend's crate depends on, its own folder included:

```text
crate aerie/backends/embedded_c
crate aerie/components/lowering
...
file aerie/Cargo.lock
file aerie/contract/aerie.h
```

The build script turns them into the build facts the code above includes: `identity.txt` and
`abi.rs` (`toolkit::inputs::write_build_facts`), `documents.rs` from the `facts/` folder
(`toolkit::embed::write_documents`) and `target.txt` from the manifest. This is the body of
`backends/embedded_c/build.rs`:

```rust
    let stated = toolkit::inputs::read_stated(&here.join("inputs.txt"), root)
        .unwrap_or_else(|why| panic!("{why}"));
    toolkit::inputs::write_build_facts(&stated, root, &out).unwrap_or_else(|why| panic!("{why}"));
    toolkit::embed::write_documents(&here.join("facts"), &out.join("documents.rs"))
        .unwrap_or_else(|why| panic!("{why}"));
    let manifest = aerie_manifest::manifest::read(&here).unwrap_or_else(|why| panic!("{why}"));
```

## 5. The facts

Put the backend's documents in `facts/`: at least `tools.json`, the tool table its `toolkit` member
reads, and the build card its `settings` and `cards` members read. The table of
[What a library states](manifest-and-facts.md) shows what each shipped backend holds.

## 6. Build and check it

Build every backend, the new one included:

```sh
sh ci/dist.sh
```

`dist/aerie_my_c/` then holds the library, its manifest and its facts. Adding a crate changes
`Cargo.lock`, which is an input of every library: commit it with the folder.

Check it against the door:

```sh
sh ci/conformance.sh
```

It ends with one line per backend, the new one included, and `identities: 4 distinct of 4
libraries`. Some rows of `ci/conformance.c` choose what they ask by the target id: the row "the
facts of its own target are answered as JSON" states a machine record picked in
`check_own_facts`, and the rows that render and build a unit run for the ids `host` and
`embedded-c`. For a new target, the first fails when its `read_stated` reads other members than
the record it is given, and the others print `NOT RUN`. Give the new target its record and rows
there, so that its line ends `0 failed, 0 not run`.

Then add the folder to git and run the legs that check a backend's folder and exports:

```sh
git add backends/my_c Cargo.lock
sh ci/gate.sh folders exports words isolation
```

- `folders`: no file of the new folder names a path of another backend. It reads the files git
  tracks, which is why the folder is added first.
- `exports`: the library exports `aerie_v1` and nothing else (or, with a runtime, exactly that
  runtime's door functions).
- `words`: the base crates still name no backend. Put the backend's own words in its folder,
  never in `components/`; `ci/base_words.txt` lists the words that are checked.
- `isolation`: the build reads only what `inputs.txt` states.

Finally, `python ci/wheels.py build` writes a wheel `raptor-backend-my-c` for it beside the others,
and `python ci/wheels.py set <version>` lists it on every platform of a release.
