# The binding and free-threaded Python

The binding is the one Python module that reaches the backends. Its distribution is `raptor-backend` and the module is
named `_aerie`. You do not import it to run kernels; hawk does that for you. This page is for those who build it or
call it from their own code.

## What the module holds

The module is generated from the C header `contract/aerie.h`, so its calls match the door by construction. It holds the
IR types `Ctx` and `Node`, the three kinds of refusal as exception classes, the door's types and integer constants, and
`RELEASE`, the version of the release it was built as. It holds no backend code. A backend is a library that the
module opens by folder.

## One file for every regular Python

For a regular interpreter the wheel is tagged `cp312-abi3`. It uses the stable ABI of Python 3.12, so the same file
serves every regular Python from 3.12 on.

## Free-threaded interpreters

A free-threaded interpreter has no stable ABI, because its object header is different. For it, `binding/build.sh` builds
the same sources against that interpreter's own API, and `python ci/wheels.py build` run by it writes a wheel tagged for
that interpreter, for example `cp314-cp314t`. Which tags a release publishes is set in `ci/wheels.py`; ask it with
`python ci/wheels.py set <version>`.

## The threading promise

The module declares that it is safe without the interpreter lock, so importing it does not turn the lock back on in a
free-threaded interpreter. What you can rely on:

- A `Ctx` and its nodes, and an opened backend's door, may be used from any thread.
- Calls on one context take turns: on a free-threaded interpreter each call takes a critical section on the object it
  touches, and the door runs calls on one context one at a time.
- The module releases the interpreter lock around a call into a backend, so a long call does not block other Python
  threads.
- The tables the module keeps have their own locks.

The tests in `binding/test_free_threaded.py` and `binding/test_door_threads.py` check this with eight threads on one
context and one door, and compare each result with the value a single thread computes. On an interpreter with the
lock they run with the lock passed between threads at every door call. The gate leg `binding_tsan` runs the same rows
under ThreadSanitizer.

## Build it

`sh binding/build.sh` needs `PYTHON`, the interpreter the module is built for, and `AERIE_EAGLE_SRC`, the root of an
eagle checkout. It looks for the raptor checkout beside this repository, or at `RAPTOR`. The file it writes goes to
`binding/build/`: `_aerie.abi3.so` for a regular interpreter, or the interpreter's own extension name when it is
free-threaded.
