# Tutorial: build a backend from source and run its gate

In this tutorial you build the three backend libraries and the binding, write the wheels, open
each backend from Python and run the gate's checks of a backend.
[Build from source](build-from-source.md) is the short reference of the same steps.

## 1. Get the four checkouts

The backends are built from this repository and three siblings, side by side in one folder. This
step needs network access:

```sh
mkdir checkouts && cd checkouts
git clone https://github.com/amasat01/aerie
git clone https://github.com/amasat01/raptor
git clone https://github.com/amasat01/aether
git clone https://github.com/amasat01/eagle
cd aerie
```

Every command from here on runs in the `aerie` folder.

## 2. Say where things are

You need Rust, a C++23 compiler, a Python of 3.12 or newer with NumPy, and LLVM's `nm`. Tell the
build where they and the siblings are:

```sh
export AERIE_EAGLE_SRC=$PWD/../eagle
export AERIE_AETHER_SRC=$PWD/../aether
export CXX=clang++
export PYTHON=python3
```

If `llvm-nm` is not on your `PATH`, also set `NM` to it.

## 3. Build the libraries

The libraries link the IR's static libraries, so build those first, in the raptor checkout:

```sh
cargo build --release --manifest-path ../raptor/Cargo.toml -p raptor_ir -p raptor_wings -p raptor_support
```

Then build every backend:

```sh
sh ci/dist.sh
ls dist
```

```text
aerie_cpu
aerie_cuda
aerie_embedded_c
```

Each folder holds one library, its manifest `aerie.json` and its `facts/`. That folder is all a
backend is.

## 4. Build the binding

```sh
sh binding/build.sh
```

It generates the module's C source from the C headers it wraps, compiles it, and runs its own
checks. The last line is:

```text
GATE GREEN
```

## 5. Open each backend from Python

```sh
PYTHONPATH=binding/build $PYTHON -c "
import _aerie
ctx = _aerie.Ctx()
for name in ['cpu', 'cuda', 'embedded_c']:
    lib = ctx.backend_open(f'dist/aerie_{name}')
    print(ctx.backend_name(lib), _aerie.RELEASE)
    ctx.backend_close(lib)
"
```

Each backend answers its name, beside the release the binding was built as:

```text
cpu 0.8.0.dev470
cuda 0.8.0.dev470
embedded_c 0.8.0.dev470
```

Your release number differs: it counts the commits since the last tag.

## 6. Write the wheels

```sh
$PYTHON ci/wheels.py build
```

It prints one line per wheel: the binding, `raptor_backend-...-cp312-abi3-...whl`, and one wheel
per backend, `raptor_backend_cpu-...`, `raptor_backend_cuda-...` and
`raptor_backend_embedded_c-...`. They land in `dist/wheels/`.

## 7. Run the gate's checks of a backend

The gate is a set of legs; each prints what it examined. Run the legs that check the backends
themselves:

```sh
sh ci/gate.sh fmt folders words abi exports conformance
```

It ends:

```text
cpu: 70 passed, 0 failed, 0 not run (none)
cuda: 62 passed, 0 failed, 4 not run (...)
embedded_c: 63 passed, 0 failed, 0 not run (none)
identities: 3 distinct of 3 libraries
skipped in total: 0 test(s), 0 leg(s) (python3.12 / clang-format / not run rows)
GREEN: fmt folders words abi exports conformance
```

On a machine without a CUDA toolkit and a GPU, the `cuda` line lists the rows it could not run.
They are printed `NOT RUN`, never counted as passes.

Then run the binding's own tests. They build the binding and the libraries again and run
`binding/test_binding.py`:

```sh
sh ci/gate.sh binding
```

Without a GPU this leg ends `SKIPPED: binding`, after the lines `not run: <why>` of the device
rows: everything else passed, and the device rows wait for a machine that has one.

## Where to go next

- [Contributing](contributing.md) lists every leg of the gate and what each one needs.
- [Add a target to a backend](add-a-target-to-a-backend.md) makes a new backend folder.
- [The door: the C contract](the-c-contract.md) is every entry a backend library answers.
