#!/bin/sh
# Builds each backend found under backends/ (a folder holding aerie.json) and puts its library, manifest and data files in one
# folder, dist/<library>: dist/aerie_cpu for backends/cpu, and so on (ci/backends.sh names the library).
# Usage: sh ci/dist.sh   (from the repository root; the libraries prune their own headers while they build, so nothing is exported first)
# aerie.json is the manifest source of the library with the version of ci/version.sh put in. The door number and the runtime door are
# the library's to state, never the manifest's.
set -e
cd "$(dirname "$0")/.."
. ./ci/backends.sh
JOBS=${JOBS:-2}
case $(uname -s) in Darwin) ext=dylib ;; *) ext=so ;; esac
version=$(sh ci/version.sh)
for id in $(backend_ids); do
  name=$(backend_library "$id")
  cargo build --release -j "$JOBS" -p ${name}_door
  folder=dist/$name
  rm -rf "$folder"; mkdir -p "$folder"
  cp target/release/lib$name.$ext "$folder/"
  cp -R backends/$id/facts "$folder/facts"
  sed -e "s/@VERSION@/$version/" backends/$id/aerie.json > "$folder/aerie.json"
done
