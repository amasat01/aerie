#!/bin/sh
# Builds each backend found under backends/ (a folder holding aerie.json) and puts its library, manifest and data files in one
# folder, dist/<library>: dist/aerie_cpu for backends/cpu, and so on (ci/backends.sh names the library).
# Usage: sh ci/dist.sh   (from the repository root; the build needs the AERIE_*_HEADERS variables the gate exports)
# aerie.json is the manifest source of the library with the door number (contract/aerie.h, the one source of it) and the version
# of ci/version.sh put in. A manifest source may hold a line `@RUNTIME@`: it becomes the runtime member when the built library
# carries the runtime door (it defines eg_ctx_new), else the line is dropped. What the library must carry is stated apart from the library
# (ci/backends.sh, backend_runtime_expected): a library that disagrees stops this script, so the manifest cannot just follow a lost door.
set -e
cd "$(dirname "$0")/.."
. ./ci/export_rules.sh
. ./ci/backends.sh
JOBS=${JOBS:-2}
case $(uname -s) in Darwin) ext=dylib ;; *) ext=so ;; esac
door=$(sed -n 's/^#define OB_ABI \([0-9]*\).*/\1/p' contract/aerie.h)
version=$(sh ci/version.sh)
# the runtime door's major, read from the eagle header the libraries are built against
: "${AERIE_EAGLE_SRC:?set AERIE_EAGLE_SRC to the eagle source root}"
runtime_major=$(sed -n 's/^#define EG_DOOR_VERSION_MAJOR \([0-9]*\).*/\1/p' "$AERIE_EAGLE_SRC/eagle/door/eg_door.h")
[ -n "$runtime_major" ] || { echo "RED: no EG_DOOR_VERSION_MAJOR in $AERIE_EAGLE_SRC/eagle/door/eg_door.h" >&2; exit 1; }
for id in $(backend_ids); do
  name=$(backend_library "$id")
  cargo build --release -j "$JOBS" -p ${name}_door
  folder=dist/$name
  rm -rf "$folder"; mkdir -p "$folder"
  cp target/release/lib$name.$ext "$folder/"
  cp -R backends/$id/facts "$folder/facts"
  if [ "$(defined_names "$folder/lib$name.$ext" | door_mode)" = "with the device runtime" ]; then have=yes; else have=no; fi
  [ "$have" = "$(backend_runtime_expected "$id")" ] \
    || { echo "RED: lib$name.$ext carries the runtime door: $have, its manifest source and the machine's toolkit say: $(backend_runtime_expected "$id")" >&2; exit 1; }
  if [ "$have" = yes ]; then
    runtime='s/@RUNTIME@/"runtime": "eagle-door\/@RUNTIME_MAJOR@",/'
  else
    runtime='/@RUNTIME@/d'
  fi
  sed -e "s/@DOOR@/$door/" -e "$runtime" -e "s/@RUNTIME_MAJOR@/$runtime_major/" -e "s/@VERSION@/$version/" backends/$id/aerie.json > "$folder/aerie.json"
done
