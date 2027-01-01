# Contributing

Every change to aerie must pass the gate. The gate is a set of legs, and each leg prints what it examined. A leg that
examined nothing is red, and a check that cannot run on your machine says `NOT RUN` or `skipped` with the reason, so a
skip is never counted as a pass.

## Run the gate

```
sh ci/gate.sh              # every leg, in order
sh ci/gate.sh clippy test  # the legs you name
make gate                  # the same as sh ci/gate.sh
make gate-test             # one leg through make
```

The legs that build need the sibling checkouts `raptor`, `aether` and `eagle` beside this repository,
`AERIE_EAGLE_SRC`, the root of the eagle checkout, and `CXX`, a C++23 compiler. Other variables are named under the legs that need them. The header
of `ci/gate.sh` states all of them.

## The legs

| Leg | What it checks |
|---|---|
| `fmt` | Rust files are formatted by `cargo fmt`. |
| `clippy` | Clippy findings per package and lint do not exceed `ci/lint_ratchet.txt`, and the file only shrinks. |
| `test` | Every Rust test passes, and every test file contributes tests. |
| `exports` | Each library exports its entry, and the runtime door's functions if it carries one, and nothing else. |
| `conformance` | Each backend, built into `dist/`, passes the checks against the door contract. |
| `binding` | The binding builds for `PYTHON` and `binding/test_binding.py` passes. |
| `binding_tsan` | The threaded rows run under ThreadSanitizer. |
| `floor` | The binding builds and passes on Python 3.12 with NumPy 2.2.5 or newer. |
| `abi` | The door number is defined once, in `contract/aerie.h`, and the library's table agrees with it. |
| `wheels` | The wheels build, install into a clean environment, and a newer set replaces them. |
| `ruff` | The Python files pass `ruff check` and `ruff format --check`. |
| `cformat` | The C files pass `clang-format` major version 23. |
| `tidy` | The loader and the binding template pass `clang-tidy`, named by `CLANG_TIDY`. |
| `words` | The shared crates name no backend, tool or architecture. |
| `folders` | No backend folder names a path in another. |
| `docs` | These pages build from nothing with every warning an error. It needs `DOCS_PYTHON`, an interpreter with `docs/requirements.txt` installed, and `SITE_SRC`, a checkout of the landing site. |
| `isolation` | A library is built from the inputs its `inputs.txt` states and nothing else, and rebuilds to the same bytes. |

`make gate-<leg>` exists for every leg except `binding_tsan` and `isolation`; run those two through `sh ci/gate.sh`.

## Skips

Five legs can skip when the machine cannot run them, and say so. `floor` skips without a Python 3.12 interpreter
(`PYTHON_FLOOR`, and `FLOOR_INCLUDE` for its headers). `cformat` skips on any other major version of `clang-format`.
`test`, `binding` and `binding_tsan` count the rows they could not run as `NOT RUN`, and the leg is listed as skipped.
`tidy` is red, not skipped, when `CLANG_TIDY` is unset. A skip proves nothing, so run the leg where it can run before
you rely on it.

## Style

The repository's own configuration is the standard: `rustfmt.toml`, `clippy.toml`, `ruff.toml` and the `.clang-tidy`
files. Format the files you touch before you commit.
