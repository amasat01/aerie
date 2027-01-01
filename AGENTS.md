# aerie

aerie holds the compiled backend libraries of the RAPTOR family and the one Python binding that reaches them. hawk (the Python front
end) writes kernels; a backend builds and runs them. Each backend is one self-contained library, found by hawk through the entry-point
group `hawk.backends` and called only through the binding. The build reads three sibling checkouts: raptor (IR and contract facts), aether
(numerics, unit writers) and eagle (the runtime door).

## Layout

- `contract/`: `aerie.h`, the C header every backend implements. `loader/`: the loader. `binding/`: the generated Python binding (`gen/` is the generator, `template/`, `build.sh`, Python tests).
- `components/`: crates the backends share (`lowering`, `manifest`, `record`, `toolkit`). `replay/`: replay crate and tests.
- `backends/cpu/`, `backends/cuda/`, `backends/embedded_c/`: one folder per backend, each with its manifest `aerie.json`; no script lists the backends.
- `variants/host/`, `tools/`, `ci/` (gate, wheel builder, isolation proof), `docs/`.

## Build and test

Environment: `PYTHON` (interpreter the binding is built for), `AERIE_EAGLE_SRC` (eagle source root; every leg that builds is red without it), `CXX` (a C++23 compiler), `CLANG_TIDY` (the tidy leg is red without it), `cargo`; `RAPTOR` names the raptor checkout (default `../raptor`).

- `make gate` runs `sh ci/gate.sh` with no leg, which runs every leg of it (`fmt clippy test exports conformance binding binding_tsan floor abi wheels ruff cformat tidy words folders docs isolation`); `make gate-<leg>` or `sh ci/gate.sh <leg> ...` runs the legs named. CI runs `sh ci/gate.sh fmt clippy test exports conformance binding floor abi wheels ruff tidy words folders`.
- `sh binding/build.sh` builds the binding and its checks; `sh ci/dist.sh` builds every backend into `dist/`; `python ci/wheels.py build` writes the wheels; `sh ci/conformance.sh` checks every backend of `dist/` against the one contract.
- Each leg prints what it examined and is red when that is nothing.

## Code standards

- Rust: `rustfmt.toml` (`max_width = 100`), clippy pedantic lints counted per package against `ci/lint_ratchet.txt`, which only shrinks (no `unwrap` or `expect` outside tests). Check: `sh ci/gate.sh fmt clippy`.
- Python: `ruff.toml` (line length 100, py312, rules `F E D`, pep257). Check: `ruff check && ruff format --check` (leg `ruff`).
- C: `.clang-format` (`ColumnLimit: 100`), pinned to clang-format major 23; `.clang-tidy`. Check: `sh ci/gate.sh cformat tidy`.
- A backend folder depends on `contract/`, `components/` and the sibling repositories only, never on another backend's folder (leg `folders`). The base crates name no backend: `ci/base_words.txt` (leg `words`).

## Commits

One plain line that states what is true after the change. No trailers, no ticket ids.

## Reference of public names

The C contract is the one header `contract/aerie.h`; every declaration carries its documentation text there. For hawk users, `python -m hawk guide` prints the usage guide of the whole stack.

## Never

- Do not edit `binding/build/` (generated, git-ignored); change `binding/gen/` or `binding/template/` and rebuild with `sh binding/build.sh`.
- Do not rewrite a line of `binding/gen/abi_layouts.txt` once its door number is released: a changed layout needs another number and another line.
- Do not raise a count in `ci/lint_ratchet.txt`; fix the finding.
- Do not name another backend's path from a backend folder.
