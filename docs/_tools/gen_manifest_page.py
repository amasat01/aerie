# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Writes docs/for-developers/manifest-and-facts.md, the page of what a backend library states.

The members of the manifest and of each target row, the words of `entry` and the example manifest
come from the manifest reader and the manifest of the CUDA backend. The documents of each backend
come from the files of its `facts/` folder. What each member or document holds is written in this
file, keyed by its name: a member or a document the sources state that has no text here (or the
reverse) stops the generator, naming it, so the page cannot leave one out.

usage: python docs/_tools/gen_manifest_page.py            write the page
       python docs/_tools/gen_manifest_page.py --check    exit 1 when the page in the tree differs
                                                          from what would be written
"""

import pathlib
import sys

import rust_source

#: The repository the page lives in, and the root its sources are read from (a test may move it).
REPO = pathlib.Path(__file__).resolve().parents[2]
ROOT = REPO
PAGE = REPO / "docs" / "for-developers" / "manifest-and-facts.md"
READER = "components/manifest/src/manifest.rs"
EXAMPLE = "backends/cuda/aerie.json"

MEMBER_TEXT = {
    "name": (
        "The backend's machine name, the same as its folder's name. It names the library file, "
        "`libaerie_<name>.dylib` on macOS and `libaerie_<name>.so` on Linux, and the library must "
        "state the same name in its entry table. A user reads it with each `_` written as `-` "
        "(`embedded_c` is shown `embedded-c`)."
    ),
    "version": "The release of the backend: one version for every package of this repository.",
    "targets": (
        "The rows of the targets the backend serves. Each backend of this repository serves one."
    ),
}

ROW_TEXT = {
    "request": (
        "The target id a user types, such as `host`, `cuda` or `embedded-c`. It is kept in its "
        "canonical spelling: lowercase, each run of spaces, dashes and underscores written as one "
        "dash."
    ),
    "about": "One line that says what the target makes.",
    "entry": "How a build for the target is entered: {entries}.",
    "format": (
        "The word for what the target's build makes, such as `host`, `ptx` or `c`. It is the word "
        "the library's build answers use."
    ),
    "class": (
        "One lowercase word for the kind of machine the target runs on, such as `cpu` or `gpu`. A "
        "user may type it where a target is named, and it stands for the one target whose row "
        "states it. A target that runs on no machine (C source) states none."
    ),
    "retired": "Request words the target was once asked by, which a request may no longer use.",
}

#: Each document of a `facts/` folder: what it holds, and the files that read it. The key is
#: (folder, file); a file every backend holds is keyed ("*", file).
DOCUMENTS = {
    ("*", "tools.json"): (
        "The tool table: how the library finds, probes and limits its tools, and which "
        "environment variables they are given.",
        ["components/toolkit/src/lib.rs"],
    ),
    ("cpu", "build.json"): (
        "The build card: the settings the library declares and the numbers its host build reads "
        "(lane runs, tiles, thread boxes).",
        ["backends/cpu/src/card.rs"],
    ),
    ("cpu", "host_build.json"): (
        "How a host unit is compiled and linked: optimisation flags, includes, defines, link "
        "lines per system.",
        ["backends/cpu/src/host_facts.rs", "backends/cpu/src/host_build.rs"],
    ),
    ("cpu", "cpu.json"): (
        "The math profiles and the select weights of the host.",
        ["backends/cpu/src/host_facts.rs"],
    ),
    ("cpu", "arm.json"): (
        "The facts of the Arm instruction set: its default math profile, its vector instruction "
        "sets and its compiler flags.",
        ["backends/cpu/src/host_facts.rs"],
    ),
    ("cpu", "x86.json"): (
        "The facts of the x86 instruction set: its default math profile, its vector instruction "
        "sets and its compiler flags.",
        ["backends/cpu/src/host_facts.rs"],
    ),
    ("cuda", "cuda_build.json"): (
        "The build card of the device: settings, lane runs, fold limits, warp and block sizes.",
        ["backends/cuda/src/card.rs"],
    ),
    ("cuda", "cuda_image.json"): (
        "How a device image is made: compilers, flags per format, the image format to choose.",
        ["backends/cuda/src/device_facts.rs"],
    ),
    ("cuda", "cuda.json"): (
        "The device facts the device units are compiled with.",
        ["backends/cuda/build.rs"],
    ),
    ("embedded_c", "build.json"): (
        "The build card: the settings the library declares and the numbers its lowering reads.",
        ["backends/embedded_c/src/card.rs"],
    ),
    ("embedded_c", "c_build.json"): (
        "The optimisation levels and the check compile of a C unit.",
        ["backends/embedded_c/src/c_facts.rs"],
    ),
}

HEAD = """# What a library states: manifest and facts

<!-- Generated by docs/_tools/gen_manifest_page.py from the manifest reader and the facts
folders. Do not edit by hand. -->

A backend library says what it is in three places:

- its **manifest**, `aerie.json`, a small JSON file in the folder beside the library;
- its **facts**, the JSON documents of its `facts/` folder, compiled into the library when it is
  built;
- its **entry table**, which states its name, its identity and the door number it speaks (see
  [The door: the C contract](the-c-contract.md)).

This page covers the first two. Each fact has one home: the manifest never states the door number
or whether the library carries a runtime, because the library states those itself.

## The manifest

Every backend folder holds the source of its manifest, `backends/<folder>/aerie.json`. This is the
one of the CUDA backend:

```json
{example}
```

`sh ci/dist.sh` copies it beside the built library, with `@VERSION@` replaced by the version of
`sh ci/version.sh`. A manifest states exactly these members:

"""

ROWS_HEAD = """
Each row of `targets` states these members:

"""

AFTER_TABLES = """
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

"""

TAIL = """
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
"""


def code_words(items):
    """Words as code spans joined in prose: `a`, `b` or `c`."""
    spans = [f"`{w}`" for w in items]
    return ", ".join(spans[:-1]) + " or " + spans[-1]


def table(head, rows):
    """A markdown table: `head` is the header cells, `rows` the rows of cells."""
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def texts_for(stated, given, what):
    """The texts of `given` in the order of `stated`; a word on one side only stops the run."""
    lacking = [w for w in stated if w not in given]
    unknown = [w for w in given if w not in stated]
    if lacking or unknown:
        raise rust_source.SourceError(
            f"{what}: the reader states {lacking or 'nothing new'} without a text here, "
            f"and this file has texts for {unknown or 'nothing extra'} that it does not state"
        )
    return [given[w] for w in stated]


def manifest_tables():
    """(the table of the manifest's members, the table of a row's members)."""
    path = ROOT / READER
    members = rust_source.words(path, "MEMBERS")
    required = rust_source.words(path, "ROW_MEMBERS")
    optional = rust_source.words(path, "OPTIONAL_ROW_MEMBERS")
    entries = code_words(rust_source.words(path, "ENTRIES"))
    top = texts_for(members, MEMBER_TEXT, "manifest members")
    rows = texts_for(required + optional, ROW_TEXT, "target row members")
    first = table(
        ["Member", "What it states"], [[f"`{m}`", t] for m, t in zip(members, top, strict=True)]
    )
    cells = [
        [f"`{m}`", "yes" if m in required else "no", t.replace("{entries}", entries)]
        for m, t in zip(required + optional, rows, strict=True)
    ]
    return first, table(["Member", "Required", "What it states"], cells)


def document_rows():
    """One row per document of the `facts/` folders: backend, document, what it holds, read by."""
    held = {}
    for folder in sorted((ROOT / "backends").iterdir()):
        for doc in sorted((folder / "facts").glob("*.json")) if (folder / "facts").is_dir() else []:
            held[(folder.name, doc.name)] = doc
    folders = {folder for folder, _ in held}
    every = {f for _, f in held if all((d, f) in held for d in folders)}
    keys = [("*", f) for f in sorted(every)] + [k for k in held if k[1] not in every]
    lacking = [f"{d}/facts/{f}" for d, f in keys if (d, f) not in DOCUMENTS]
    unknown = [f"{d}/{f}" for d, f in DOCUMENTS if (d, f) not in keys]
    if lacking or unknown:
        raise rust_source.SourceError(
            f"facts documents: {lacking or 'none'} have no text here; "
            f"texts here for documents the folders do not hold: {unknown or 'none'}"
        )
    rows = []
    for key in keys:
        holds, readers = DOCUMENTS[key]
        for reader in readers:
            if not (ROOT / reader).is_file():
                raise rust_source.SourceError(f"{reader}: the reader of {key[1]} is not there")
        shown = "every one" if key[0] == "*" else key[0].replace("_", "-")
        read_by = ", ".join(f"`{r}`" for r in readers)
        rows.append([shown, f"`{key[1]}`", holds, read_by])
    return rows


def page():
    """The text of the page."""
    first, rows = manifest_tables()
    example = (ROOT / EXAMPLE).read_text().rstrip("\n")
    docs = table(["Backend", "Document", "What it holds", "Read by"], document_rows())
    return (
        HEAD.replace("{example}", example) + first + ROWS_HEAD + rows + AFTER_TABLES + docs + TAIL
    )


def main(argv):
    """Runs the mode argv names; returns the exit status."""
    name = pathlib.Path(__file__).name
    try:
        text = page()
    except rust_source.SourceError as why:
        print(f"{name}: {why}")
        return 1
    shown = PAGE.relative_to(REPO)
    if argv[1:] == ["--check"]:
        if not PAGE.exists() or PAGE.read_text() != text:
            print(f"stale: {shown} differs from what {name} writes; run it")
            return 1
        print(f"current: {shown}")
        return 0
    if argv[1:]:
        print(__doc__)
        return 2
    PAGE.write_text(text)
    print(f"wrote {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
