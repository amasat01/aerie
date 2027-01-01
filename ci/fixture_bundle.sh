#!/bin/sh
# Packs the loader's fixture libraries of each platform into one bundle, the form in which hawk's release gate fetches them.
# Usage: sh ci/fixture_bundle.sh <version> <folder holding fixtures-<platform>/ folders> <out folder>
# Writes <out>/aerie-fixtures-<version>-<platform>.tar.gz for each platform folder, and <out>/aerie-fixtures-<version>-sums.txt.
# A bundle unpacks into one folder, aerie-fixtures-<version>-<platform>/, holding what hawk's loader tests open and nothing else:
# abi1/ (a backend folder whose library has the wrong door number: its aerie.json and libaerie_abi1) and libfixture_unit (a
# library that lacks the entry symbol). That folder is what hawk's AERIE_FIXTURES names.
# They are tiny C libraries built from the contract header and the door's test source, so they depend on the platform and on the
# version of the backends, and not on the interpreter.
set -eu
[ $# -eq 3 ] || { echo "usage: sh ci/fixture_bundle.sh <version> <fixture folders> <out folder>" >&2; exit 2; }
version=$1 from=$2
mkdir -p "$3"
out=$(cd "$3" && pwd)
found=0
for dir in "$from"/fixtures-*; do
  [ -d "$dir" ] || continue
  platform=${dir##*/fixtures-}
  name=aerie-fixtures-$version-$platform
  stage=$(mktemp -d "${TMPDIR:-/tmp}/fixture_bundle.XXXXXX")
  mkdir "$stage/$name"
  [ -f "$dir/abi1/aerie.json" ] || { echo "ci/fixture_bundle.sh: $dir holds no abi1/aerie.json" >&2; exit 1; }
  cp -R "$dir/abi1" "$stage/$name/"
  for lib in fixture_unit; do
    # exactly one file per library, whatever the platform's suffix
    set -- "$dir"/lib$lib.so "$dir"/lib$lib.dylib
    [ -f "$1" ] || shift
    [ -f "$1" ] || { echo "ci/fixture_bundle.sh: $dir holds no lib$lib" >&2; exit 1; }
    cp "$1" "$stage/$name/"
  done
  tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
  rm -rf "$stage"
  found=$((found + 1))
done
[ "$found" -gt 0 ] || { echo "ci/fixture_bundle.sh: no fixtures-<platform> folder in $from" >&2; exit 1; }
(cd "$out" && sha256sum aerie-fixtures-"$version"-*.tar.gz > "aerie-fixtures-$version-sums.txt")
ls -l "$out"
