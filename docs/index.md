```{raw} html
<div class="raptor-hero">
  <img class="raptor-reveal dark-light" src="_static/brand/wide_family_aerie.svg" alt="aerie">
</div>
```

# aerie

aerie is the library that makes the backends of the RAPTOR family. A backend is the part that turns a kernel into
something a machine can run: a shared library for the CPU, a CUDA image for a GPU, or freestanding C source for an
embedded build.

If you want to run kernels, you do not need this site. You install hawk, which brings what it needs, and you type
`backend` where you choose how a kernel runs. The page
[Install and choose a backend](https://amasat01.github.io/hawk/content/installation.html) in the
hawk documentation shows how to pick one for your machine.

Read on if you build the backends, write one, or call one from C.

```{raw} html
:file: _static/ecosystem/ecosystem_cards_aerie.html
```

## What aerie contains

aerie ships four packages. They are built from one repository and always carry the same version.

| Package | What it holds | Folder in the repository |
|---|---|---|
| `raptor-backend` | The Python binding, the module `_aerie`, which reaches every backend | `binding/` |
| `raptor-backend-cpu` | The backend for the CPU of the machine | `backends/cpu/` |
| `raptor-backend-cuda` | The backend for NVIDIA GPUs | `backends/cuda/` |
| `raptor-backend-embedded-c` | The backend that writes freestanding C | `backends/embedded_c/` |

The other folders are shared. `contract/` holds `aerie.h`, the one C header that every backend implements. `loader/`
holds the small C loader that opens a backend library. `components/` holds the crates that the backends have in common.

## How the pieces work together

Each backend is one compiled library with a manifest, `aerie.json`, beside it. The manifest names the backend and the
targets it serves. A backend folder depends on `contract/`, `components/` and the sibling repositories `raptor`,
`aether` and `eagle`, never on the folder of another backend.

The binding is the only way hawk calls a backend. hawk finds the installed backends through the entry-point group
`hawk.backends`, and the binding opens each library. hawk never imports a backend, and a backend wheel contains no
Python module.

The binding refuses a backend that speaks a door number it does not know. The door is the C contract in
`contract/aerie.h`: the one header every backend implements, with a number that changes whenever the contract does.

## Where to go next

- [The binding and free-threaded Python](for-developers/the-binding-and-free-threaded-python.md) explains the one
  module and what you can promise when you call it from several threads.
- [Contributing](for-developers/contributing.md) lists the checks a change must pass.
- [Writing your own backend](for-developers/writing-your-own-backend.md) says what is planned for authors of new
  backends.

aerie is released under the Apache-2.0 licence.

```{toctree}
:caption: For everyone
:maxdepth: 1
:hidden:

for-everyone/packages-and-versions
```

```{toctree}
:caption: For developers
:maxdepth: 1
:hidden:

for-developers/build-a-backend-from-source-and-run-its-gate
for-developers/build-from-source
for-developers/the-c-contract
for-developers/manifest-and-facts
for-developers/add-a-target-to-a-backend
for-developers/the-published-build-record
for-developers/the-binding-and-free-threaded-python
for-developers/contributing
for-developers/writing-your-own-backend
```
