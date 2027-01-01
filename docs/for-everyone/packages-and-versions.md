# Packages and versions

This repository makes four Python packages. Users never install them by hand: hawk depends on the
binding and the cpu backend, and its extras bring the others. The hawk page
[Install and choose a backend](https://amasat01.github.io/hawk/content/installation.html) shows
what to install for your machine.

## Which package serves which target

| Package | Holds | Target it serves | Platforms of a release |
|---|---|---|---|
| `raptor-backend` | The binding, the one module `_aerie` | none: it reaches every backend | Linux x86-64 and arm64, macOS arm64 |
| `raptor-backend-cpu` | The cpu backend | `host` (class word `cpu`) | Linux x86-64 and arm64, macOS arm64 |
| `raptor-backend-cuda` | The cuda backend | `cuda` (class word `gpu`) | Linux x86-64 and arm64 |
| `raptor-backend-embedded-c` | The embedded-c backend | `embedded-c` | Linux x86-64 and arm64, macOS arm64 |

The target rows come from each backend's manifest ([What a library states](../for-developers/manifest-and-facts.md)).
The platforms and Python tags of a release are one table in `ci/wheels.py`, and this prints every
wheel file a release publishes:

```sh
python ci/wheels.py set 0.8.0
```

For 0.8.0 that is 17 wheels.

### What each wheel holds

- The binding's wheel holds one file, the module `_aerie`. Its tag is `cp312-abi3`: one file for
  every regular Python from 3.12. A free-threaded Python has no stable ABI, so a release also has
  one binding wheel per free-threaded Python, tagged `cp314-cp314t` and `cp315-cp315t`.
- A backend's wheel holds the backend's folder as data, the library, its manifest and its facts,
  and an entry point in the group `hawk.backends`, named by the manifest's `name`, whose value is
  that folder. It holds no Python module: hawk finds the folder through the entry point and opens
  the library through the binding.

## One version for every package

All four packages carry one version, and `sh ci/version.sh` is its one owner: on a tagged commit
`vX.Y.Z` it is `X.Y.Z`, and N commits later it is the next patch number with `.devN`. `ci/dist.sh`
writes it into every manifest, and `python ci/wheels.py build` stops when the manifests state
different versions. The binding states the release it was built as in its constant
`_aerie.RELEASE`.

hawk has its own version. Its package metadata states the range of `raptor-backend` releases it
works with, and on the first use of the binding hawk compares `_aerie.RELEASE` with that range. A
release outside it is refused by name:

```text
hawk <version> is released for raptor-backend <range>; the installed binding is <release>: install a matching raptor-backend
```

## The door number

The binding and a backend library also agree on the door number, `OB_ABI` in `contract/aerie.h`.
A library reads it from the header when it is built, and the binding refuses to open a library of
another number, with the code `door_number`:

```text
open: the library speaks backend door N, this binding speaks M
```

The number moves with any change of the entry table, of a struct that crosses the door, or of a
key, member or meaning of a text that crosses it. [The door: the C contract](../for-developers/the-c-contract.md)
is the whole contract.
