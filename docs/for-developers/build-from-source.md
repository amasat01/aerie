# Build from source

This page builds every backend library, the binding and the wheels from a checkout, then checks
them. If you only want to run kernels, install hawk instead: it brings the binding and the cpu
backend.

[The tutorial](build-a-backend-from-source-and-run-its-gate.md) walks through the same build once,
step by step, with what each step prints.

## What you need

- **The sibling checkouts.** The build reads three repositories beside this one, in the same
  folder: `raptor` (the IR and its C headers), `aether` (the numerics and the unit writers) and
  `eagle` (the runtime door). The folder looks like this:

  ```text
  checkouts/
    aerie/
    aether/
    eagle/
    raptor/
  ```

  A release is built from the sibling tags `ci/siblings.lock` names.
- **Rust**, with `cargo` on `PATH`.
- **A C++23 compiler**, named by `CXX`. The cpu library compiles its runtime with it.
- **A Python 3.12 or newer**, named by `PYTHON`: the binding is built for it. The binding's tests
  also need NumPy in it.
- **LLVM's `nm`**, on `PATH` as `llvm-nm` or named by `NM`. The binding's build reads the IR's
  static library, which is LLVM bitcode that only LLVM's `nm` reads.

## The variables

| Variable | Needed by | What it names |
|---|---|---|
| `AERIE_EAGLE_SRC` | every step that builds or checks a library | The eagle checkout. The runtime is compiled from its `eagle/door/` sources, and the binding against its door header. |
| `AERIE_AETHER_SRC` | the `binding` and `floor` legs | The aether checkout, whose example project the binding's tests raise. |
| `CXX` | `ci/dist.sh`, the gate | The C++23 compiler. |
| `PYTHON` | `binding/build.sh`, the gate | The interpreter the binding is built for. |
| `NM` | `binding/build.sh` | LLVM's `nm`, when `llvm-nm` is not on `PATH`. |
| `JOBS` | `ci/dist.sh`, the gate | How many build jobs cargo runs; 2 when unset. |
| `RAPTOR` | `binding/build.sh`, `ci/conformance.sh`, the gate | The raptor checkout, when it is not the sibling `../raptor`. |
| `AERIE_SANITIZE` | `ci/dist.sh`, `binding/build.sh` | `thread` builds the binding and the cpu library's C and C++ objects with ThreadSanitizer. Any other value is refused. |
| `HAWK_NVCC` | the cuda library's build | The CUDA compiler, when `nvcc` is not on `PATH`. |

Set the three that every build needs, from the `aerie` folder:

```sh
export AERIE_EAGLE_SRC=$PWD/../eagle
export CXX=clang++
export PYTHON=python3
```

## The steps

Run every command from the `aerie` folder.

1. Build the IR's static libraries in the raptor checkout. The libraries link them, so they come
   first:

   ```sh
   cargo build --release --manifest-path ../raptor/Cargo.toml -p raptor_ir -p raptor_wings -p raptor_support
   ```

2. Build every backend into `dist/`:

   ```sh
   sh ci/dist.sh
   ```

   Each backend gets a folder, `dist/aerie_cpu/`, `dist/aerie_cuda/` and
   `dist/aerie_embedded_c/`, which holds its library, its manifest `aerie.json` with the version
   put in, and its `facts/`. A backend is found by its manifest: no script lists them.

3. Build the binding:

   ```sh
   sh binding/build.sh
   ```

   It writes the module into `binding/build/` (`_aerie.abi3.so` for a regular interpreter), runs
   its own checks and ends with `GATE GREEN`.

4. Write the wheels into `dist/wheels/`:

   ```sh
   $PYTHON ci/wheels.py build
   ```

   It writes four wheels: `raptor-backend` (the binding) and one `raptor-backend-<name>` per
   backend.

5. Check every backend against the door:

   ```sh
   sh ci/conformance.sh
   ```

   It prints one line per backend, such as `cpu: 70 passed, 0 failed, 0 not run (none)`. A check
   that needs the backend's own machine, such as a GPU, is printed `NOT RUN` with its reason and is
   never counted as a pass.

6. Run the gate, or the legs you need: see [Contributing](contributing.md).

   ```sh
   sh ci/gate.sh
   ```

## The cuda library without a CUDA toolkit

The cuda library carries the device runtime only when the machine that builds it has a CUDA
toolkit: `HAWK_NVCC`, else `nvcc` on `PATH`. Without one (a Mac, a machine with no CUDA) it is
built without the runtime: it exports `aerie_v1` alone, and its machine answer says it does not run
there. The conformance line of `cuda` then lists the rows it could not run.

## Check that it worked

Open each built backend through the binding:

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

It prints each backend's name and the release the binding was built as, for example
`cpu 0.8.0.dev470`.

## The version

`sh ci/version.sh` prints the version every wheel and manifest carries. On a tagged commit
`vX.Y.Z` it is `X.Y.Z`; N commits later it is the next patch number with `.devN`. The page
[Packages and versions](../for-everyone/packages-and-versions.md) says how the versions fit
together.
