#!/bin/sh
# What the scripts of ci/ know about the backends: the list comes from the manifests under backends/, and one backend's own rules
# are read from its folder. Sourced from the repository root.

# The folder names of the backends, one per line: a backend is a folder of backends/ holding aerie.json.
backend_ids() {
  for manifest in backends/*/aerie.json; do basename "$(dirname "$manifest")"; done
}

# The loadable library of backend $1, without prefix and suffix (aerie_cpu for libaerie_cpu.dylib): `aerie_` and the manifest's name,
# the file name the loader derives.
backend_library() {
  sed -n 's/^  "name": "\(.*\)",$/aerie_\1/p' "backends/$1/aerie.json"
}

# How backend $1 carries the runtime door, from its manifest source: `always` (the source states the runtime), `built` (the source
# holds the @RUNTIME@ line: the manifest states it when the built library carries it) or `never`.
backend_runtime() {
  if grep -q '"runtime"' "backends/$1/aerie.json"; then echo always
  elif grep -q '@RUNTIME@' "backends/$1/aerie.json"; then echo built
  else echo never; fi
}

# Whether the library of backend $1 must carry the runtime door, from the manifest source and the machine and never from the built library:
# `yes` when the source states the runtime, `no` when it does not, and for a source with the @RUNTIME@ line `yes` exactly when a CUDA
# toolkit is found the way the library's build script finds it (HAWK_NVCC, else nvcc on PATH; HAWK_DEVICE_COMPILER=nvrtc selects none).
backend_runtime_expected() {
  case $(backend_runtime "$1") in
    always) echo yes ;;
    never) echo no ;;
    *)
      if [ "${HAWK_DEVICE_COMPILER:-}" != nvrtc ] && { [ -n "${HAWK_NVCC:-}" ] || command -v nvcc >/dev/null 2>&1; }; then echo yes; else echo no; fi
      ;;
  esac
}

# The folder of the backend whose first target has entry $1 (host or device): the one the binding's tests open for that kind.
backend_with_entry() {
  grep -l "\"entry\": \"$1\"" backends/*/aerie.json | head -1 | xargs dirname | xargs basename
}
