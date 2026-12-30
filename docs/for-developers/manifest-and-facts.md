# What a library states: manifest and facts

A backend library says what it is in three places:

- its **manifest**, `aerie.json`, a small JSON file in the folder beside the library;
- its **facts**, the JSON documents of its `facts/` folder, compiled into the library when it is built;
- its **entry table**, which states its name, its identity and the door number it speaks (see
  [The door: the C contract](the-c-contract.md)).

This page covers the first two. Each fact has one home: the manifest never states the door number
or whether the library carries a runtime, because the library states those itself.

## The manifest

Every backend folder holds the source of its manifest, `backends/<folder>/aerie.json`. This is the
one of the CUDA backend:

```json
{
  "name": "cuda",
  "version": "@VERSION@",
  "targets": [
    {
      "request": "cuda",
      "about": "CUDA device image for one GPU architecture",
      "class": "gpu",
      "entry": "device",
      "format": "ptx"
    }
  ]
}
```

`sh ci/dist.sh` copies it beside the built library, with `@VERSION@` replaced by the version of
`sh ci/version.sh`. A manifest states exactly these members:

| Member | What it states |
|---|---|
| `name` | The backend's machine name, the same as its folder's name. It names the library file, `libaerie_<name>.dylib` on macOS and `libaerie_<name>.so` on Linux, and the library must state the same name in its entry table. A user reads it with each `_` written as `-` (`embedded_c` is shown `embedded-c`). |
| `version` | The release of the backend: one version for every package of this repository. |
| `targets` | The rows of the targets the backend serves. Each backend of this repository serves one. |

Each row of `targets` states these members:

| Member | Required | What it states |
|---|---|---|
| `request` | yes | The target id a user types, such as `host`, `cuda` or `embedded-c`. It is kept in its canonical spelling: lowercase, each run of spaces, dashes and underscores written as one dash. |
| `about` | yes | One line that says what the target makes. |
| `entry` | yes | How a build for the target is entered: `host`, `device` or `source`. |
| `format` | yes | The word for what the target's build makes, such as `host`, `ptx` or `c`. It is the word the library's build answers use. |
| `class` | no | One lowercase word for the kind of machine the target runs on, such as `cpu` or `gpu`. A user may type it where a target is named, and it stands for the one target whose row states it. A target that runs on no machine (C source) states none. |
| `retired` | no | Request words the target was once asked by, which a request may no longer use. |

The manifest reader, `components/manifest/src/manifest.rs`, refuses a manifest by name when:

- a member is missing, or a member it does not know is present (a misspelt key is refused, never
  ignored);
- it states `wings` (a backend keeps its wings inside its library);
- a row lacks a member, states an unknown one, or has an `entry` that is not one of the three
  words;
- a `request` or a `retired` word is not a valid target id;
- one target id is stated in two rows.

### What a search does with the rows

The caller gives a list of backend folders and gets back a roster (`ob_roster`). Over all the
backends it finds:

- two backends that serve one target id are refused by name;
- the backend whose row has `entry: "host"` is the one that enters host memory, and two such
  backends are refused ("two libraries enter host memory: ...; remove one from the search path");
- a target named `<id>:<ordinal>` is a place on a device row (`entry: "device"`), such as `cuda:1`.

## The facts

The files of `backends/<folder>/facts/` are the backend's facts: the numbers and rules its builds
read, such as its tool table, its optimisation levels and the widths its writer may use. The build
script of each backend compiles every file of that folder into the library
(`toolkit::embed::write_documents`), and `sh ci/dist.sh` also copies the folder beside the library,
so you can read what a built library holds.

The library only ever reads its compiled copy. A caller cannot replace a document: a request or a
stated machine that brings one is refused ("the library's cards are compiled in; a stated card is
not taken"), and a document that does not match its schema is a defect of the library, refused by
the name of the file.

The entry `ob_card(lib, name)` answers the text of one document by its file name, for example
`ob_card(lib, "tools.json", &out)`. A name the library does not hold is refused by name.

### The documents of each backend

| Backend | Document | What it holds | Read by |
|---|---|---|---|
| every one | `tools.json` | The tool table: how the library finds, probes and limits its tools, and which environment variables they are given. | `components/toolkit` (`Toolkit::new`) |
| cpu | `build.json` | The build card: the settings the library declares and the numbers its host build reads (lane runs, tiles, thread boxes). | `backends/cpu/src/card.rs` |
| cpu | `host_build.json` | How a host unit is compiled and linked: optimisation flags, includes, defines, link lines per system. | `backends/cpu/src/host_facts.rs`, `host_build.rs` |
| cpu | `cpu.json` | The math profiles and the select weights of the host. | `backends/cpu/src/host_facts.rs` |
| cpu | `arm.json`, `x86.json` | The facts of each instruction set: its default math profile, its vector instruction sets and its compiler flags. | `backends/cpu/src/host_facts.rs` |
| cuda | `cuda_build.json` | The build card of the device: settings, lane runs, fold limits, warp and block sizes. | `backends/cuda/src/card.rs` |
| cuda | `cuda_image.json` | How a device image is made: compilers, flags per format, the image format to choose. | `backends/cuda/src/device_facts.rs` |
| cuda | `cuda.json` | The device facts the device units are compiled with. | `backends/cuda/build.rs` |
| embedded-c | `build.json` | The build card: the settings the library declares and the numbers its lowering reads. | `backends/embedded_c/src/card.rs` |
| embedded-c | `c_build.json` | The optimisation levels and the check compile of a C unit. | `backends/embedded_c/src/c_facts.rs` |

The reader named in the last column is the one place that states each document's members.

### The answers built from the facts

Three entries answer records made from these documents:

- `ob_facts(lib, target, compiler, stated, &out)` answers the machine facts of the target for a
  compiler identity, with the member `writer` added. `stated` is `NULL` for the machine that is
  running, or a JSON record of the machine the build is for. A target the library does not serve
  is refused, naming the target it serves.
- `ob_writer(lib, &out)` answers exactly that `writer` member alone: compiled constants, asked of
  no machine.
- `ob_machine(lib, ask, &out)` answers the machine the library's tools run on. A caller hands this
  answer, as given, to `ob_lower` and `ob_build`.

## Check it

`sh ci/conformance.sh` checks the built folder of every backend under `dist/`: that the manifest
names the backend as its folder does and states the version, that the folder ships its `facts/`,
and that the library answers its own facts and refuses every other target by name. It prints one
line per backend, for example:

```text
embedded_c: 63 passed, 0 failed, 0 not run (none)
```

[Build from source](build-from-source.md) shows how to build `dist/` first.
