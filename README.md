# aerie

The compiled backend libraries of the RAPTOR family and the one Python binding that reaches them.

<p align="center">
  <a href="https://amasat01.github.io/"><b>The RAPTOR family</b></a><br>
  <a href="https://amasat01.github.io/hawk/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_hawk_aerie_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_hawk_aerie_light.svg" alt="hawk" width="430"></picture></a>
  <a href="https://amasat01.github.io/aerie/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_aerie_aerie_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_aerie_aerie_light.svg" alt="aerie" width="430"></picture></a><br>
  <a href="https://amasat01.github.io/eagle/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_eagle_aerie_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_eagle_aerie_light.svg" alt="eagle" width="430"></picture></a>
  <a href="https://amasat01.github.io/aether/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_aether_aerie_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_aether_aerie_light.svg" alt="aether" width="430"></picture></a><br>
  <a href="https://amasat01.github.io/raptor/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_raptor_aerie_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/aerie/main/docs/_static/ecosystem/ecosystem_card_raptor_aerie_light.svg" alt="raptor" width="430"></picture></a>
</p>

[hawk](https://github.com/amasat01/hawk) writes kernels; a backend builds and runs them. Each backend is one
self-contained compiled library. hawk finds an installed backend through the entry-point group `hawk.backends` and
calls it only through the binding: no backend is imported, and hawk holds no backend code. The door is the C contract
`contract/aerie.h`, the one header every backend implements.

## What is here

| Folder | Holds |
|---|---|
| `contract/` | the C header every backend implements |
| `binding/` | the generated Python binding module, wheel `raptor-backend` |
| `components/` | the crates the backends share |
| `backends/cpu/` | the host backend, wheel `raptor-backend-cpu` |
| `backends/cuda/` | the CUDA backend, wheel `raptor-backend-cuda` |
| `backends/embedded_c/` | the backend that writes freestanding C, wheel `raptor-backend-embedded-c` |
| `ci/` | the build, the gate and the wheel builder |

A backend is found by its manifest `backends/<name>/aerie.json`; no script lists the backends. A backend folder
depends on `contract/`, `components/` and the sibling repositories `raptor`, `aether` and `eagle`, never on another
backend's folder (`sh ci/gate.sh folders` checks it).

## Install

Users install hawk, which brings the binding and the host backend; the
[hawk installation page](https://amasat01.github.io/hawk/content/installation.html) says how to choose another.

## Build

The build reads three sibling checkouts beside this folder: `raptor` (the IR and the contract's facts), `aether`
(the numerics and the unit writers) and `eagle` (the runtime door), and this folder is named `aerie`. It needs these
settings:

- `PYTHON`: the interpreter the binding is built for (Python 3.12 or newer).
- `AERIE_EAGLE_SRC`: the root of the eagle checkout.
- `CXX`: a C++23 compiler.
- `NM`: LLVM's `llvm-nm`, which reads raptor's archives when it is not on `PATH`.
- `RAPTOR`: the raptor checkout, `../raptor` when unset.
- `cargo` on `PATH`.

The libraries and the binding take raptor's release archives from `raptor/target/release` of that checkout, whatever
`CARGO_TARGET_DIR` says, so build them first:

```
export PYTHON=/path/to/python3 AERIE_EAGLE_SRC=/path/to/eagle CXX=/path/to/clang++ NM=/path/to/llvm-nm
cargo build --release --manifest-path ../raptor/Cargo.toml -p raptor_ir -p raptor_wings -p raptor_support
sh ci/dist.sh                 # every backend into dist/
sh binding/build.sh           # the binding and its checks
"$PYTHON" ci/wheels.py build     # the wheels into dist/wheels/
sh ci/conformance.sh          # every backend of dist/ against the door contract
sh ci/gate.sh                 # the whole gate
```

## Versions

All wheels of this repository carry one version, from the tag `vX.Y.Z` (`ci/version.sh`). hawk has its own version
and states the range of backend versions it works with. A backend's manifest states the door number it speaks, and
the binding refuses a number it does not know.

The binding wheel is `cp312-abi3`: one file for every regular Python from 3.12. A free-threaded interpreter has no
stable ABI, so `sh binding/build.sh` run with one builds the same sources against its own API, and `python ci/wheels.py
build` run by it writes a `cp314-cp314t` wheel (the tag of that interpreter). The module declares itself safe without the
interpreter lock, so importing it leaves a free-threaded interpreter's lock off.

## Licence

Apache-2.0.
