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

# The folder of the backend whose first target has entry $1 (host or device): the one the binding's tests open for that kind.
backend_with_entry() {
  grep -l "\"entry\": \"$1\"" backends/*/aerie.json | head -1 | xargs dirname | xargs basename
}
