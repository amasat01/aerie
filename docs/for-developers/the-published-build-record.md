# The published build record

When a build is done, `ob_publish` puts it in one folder, its place, and writes the record of what
the place holds: `published.json`. `ob_published` reads a build back from that record. This page
is every file and member of a published build, so that you can read one or load one without the
front end.

The code is `components/record/src/store.rs` (the place and the record) and
`components/record/src/description.rs` (the description of each unit).

## Where a build lands

A build is published under a root, which is one of two kinds. The `where` member of the publish
inputs says which:

- `"store"`: the cache a front end names. The first publish under it writes the marker
  `store.json` (`{"format":"aerie-store","version":1}`). `ob_store("reset", root, &out)` removes
  the folders the store wrote, `units/`, `builds/`, `headers/` and `jobs/`, and nothing else, and
  refuses a root without the marker.
- `"folder"`: a work folder a user names. It is never marked, and it also holds `names/`.

Either way the build lands in `<root>/builds/<key>/`, where the key is the 64 hex digits of
`ob_build_key`. It lands whole or not at all: its files are written into a private sibling folder,
which is then renamed into place. A place that already holds the whole build is answered as it is,
and nothing of it is written. Builds of different keys never share a place, so one work folder
holds many builds.

In a work folder, `names/<sha256 of the unit name>` states which build last published each unit:

```json
{"unit":"scale","key":"19e9d1009ab0185d129d8fe696749f95e8a5feb0768b94e4235e7567330790c7"}
```

A later build of the same unit name takes the entry over, and the older build is kept.

## What a place holds

This is the place of one kernel, `scale`, built for the host target into a work folder:

```text
builds/19e9d1009ab0185d129d8fe696749f95e8a5feb0768b94e4235e7567330790c7/
  published.json      the record
  units               the library of the set
  scale -> units      the unit's name, a link to the library
  scale.cpp           the source the build compiled
```

Every file but `published.json` is listed in the record with its SHA-256, and `ob_published`
checks every one before it answers: a file that is missing or differs is refused by name.

## The record, `published.json`

| Member | What it holds |
|---|---|
| `key` | The build's key, the name of its place. |
| `library` | The file name of the set's library in the place. |
| `loads` | The backend whose runtime loads the build, as a user reads its name (for example `cpu`). |
| `units` | One entry per unit of the build, in the order of the build's answer. |
| `files` | Every file of the place but the record, each with its SHA-256, sorted by name. |

Each entry of `units`:

| Member | What it holds |
|---|---|
| `name` | The unit's name. |
| `digest` | The SHA-256 of the unit's description as written here. |
| `description` | What the unit is, for whoever binds and runs it (below). |
| `image_file` | The file of the place that holds the unit's image. Present only for a unit whose target makes an image, such as a device image. |

### The description

A description is a JSON object with no version member. A member it does not know is refused by
name, so a reader never meets a member it cannot place.

It holds the members the lowering fills for the binder (the kernel, its arguments and planes, its
dispatch and its stages; hawk's page of build settings and description keys lists them), then
these members, in this order:

| Member | What it holds |
|---|---|
| `address_bytes` | The width of an element index of the unit: 4 or 8 bytes. |
| `reads_first` | The planes the kernel reads before it writes them, sorted. |
| `planes` | Every plane the kernel binds, over all its stages and group members, sorted. |
| `loads` | The backend whose runtime loads the unit, as a user reads its name. |
| `targets` | One record per target of the build, sorted by target id. |

Each record of `targets` states what the target makes of the unit:

| Member | What it holds |
|---|---|
| `entry` | The entry the target's code is called by, or `null`. |
| `box` | The target's thread box of the launch, or `null`. |
| `steps_reverse` | The target's table of reverse steps, or `null`. |
| `facts` | The facts the serving library states of the unit, by name. |
| `block`, `team` | Only for a form that this target's library alone writes: the threads of a block and its team (`threads`, `lanes`, `warps`). |
| `plan` | Only where the target's library lowers the unit differently: the members it states in place of the shared ones. |

The publish adds what the build made:

| Member | What it holds |
|---|---|
| `format` | The format of what the build made, the word of the manifest row's `format`. |
| `figures` | The figures the build's tools stated. |
| `measured` | What the build measured of the unit's launch, or `null`. |
| `stated` | What the target's machine stated of itself for the build: its tools and the headers it compiled against. |
| `seconds` | The seconds the build call took, or `null`. It is never part of the key. |
| `complaint` | What the compiler said while it succeeded, warnings and notes as text, or `null`. The command it ran is not kept. |

## Reading a build back

`ob_published(folder, ask, &out)` reads a build and answers its record with one more member,
`place`, the build's folder. `ask` is `{"key": <key> | null, "unit": <name> | null}`, with at most
one of them given:

- a folder that holds a `published.json` is one build's place, and answers that build;
- `key` reads `<folder>/builds/<key>`; a key nobody published answers `{"place": null}`;
- `unit` reads the build its name entry states; a unit nobody built is refused, naming the units
  that were built;
- with neither, the folder's one build is read, and a folder of several builds is refused, naming
  them: name the kernel to load, or read a build's place.

[The door: the C contract](the-c-contract.md) states every refusal of `ob_publish` and
`ob_published` word for word.
