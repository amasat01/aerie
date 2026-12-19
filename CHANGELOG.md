# Changelog

Releases are on [GitHub](https://github.com/amasat01/aerie/releases): the notes are the pull request body. The top heading
below is the version of the next release and of all four wheels (`raptor-backend`, `raptor-backend-cpu`,
`raptor-backend-cuda`, `raptor-backend-embedded-c`).

## 0.8.0 (unreleased)

First release of the backend libraries as their own repository: the generated binding and one self-contained compiled library
per backend, for manylinux x86-64, manylinux arm64 and macOS arm64.

### Added

- **The binding, `raptor-backend`.** One Python module generated from the C header every backend implements. hawk reaches every backend through it; it holds no backend code. It is `cp312-abi3`, one file for every regular Python from 3.12, and a free-threaded interpreter gets a wheel built against its own API; the module declares itself safe without the interpreter lock and releases it around calls into a backend.
- **`raptor-backend-cpu`, `raptor-backend-cuda` and `raptor-backend-embedded-c`.** One self-contained compiled library per backend, each with its facts, manifest and the headers it compiles against, so a kernel needs no header from anywhere else. The host backend finds its compiler from `$HAWK_CXX`, then `$CXX`, then `g++`, builds, and keeps the result in the build cache; the CUDA backend lists the PTX version of every CUDA 12.6 to 13.5 release.
- **Backends are found by manifest.** A backend is a folder with `aerie.json`, found through the entry-point group `hawk.backends` and `HAWK_BACKEND_PATH`; a backend depends on the contract and the shared crates only, never on another backend. The binding refuses a backend that speaks a door number it does not know.
- **A library states what its environment decides.** The cpu library's identity holds `AERIE_SANITIZE` (unset and `thread` are two libraries), and the cuda library's holds the version of the device compiler it embeds, or `none` when it was built without one. A build stored before this gets a new identity once.
- **One version for all wheels,** taken from the tag `vX.Y.Z`; `publish.yml` uploads the tested wheels of all four projects together, and a release stops by name on a sibling tag that does not exist.
- **A conformance program** (`sh ci/conformance.sh`) that runs every built backend against the one door contract.
