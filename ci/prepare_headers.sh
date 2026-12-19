#!/bin/sh
# Prunes the header trees of the libraries that embed headers into <out>/<backend>/<tree>, printing the files and bytes of each.
# A backend embeds headers when its folder holds headers.sh; that script writes the trees of the backend, and this one stages the
# IR tree they all share.
# Usage: sh ci/prepare_headers.sh <out> <aether checkout> <eagle checkout>   (run from the repository root)
set -e
out=$1; aether=$2; eagle=$3
embedding=$(for script in backends/*/headers.sh; do basename "$(dirname "$script")"; done)
for id in $embedding; do
  echo "== $id (files, bytes)"
  sh "backends/$id/headers.sh" "$out/$id" "$aether" "$eagle"
done
# The raise entry links the two recording archives with their C headers: the tree the libraries embed is the layout the raise
# driver reads (the header folders of the raptor checkout and the IR and wings archives under target/release), staged from the
# built raptor sibling. The header folders are the library's `tree ir` lines of its inputs.txt, the integer header's among them;
# the wings archive declares the kinds a traced kernel records beyond the core ones.
raptor=../raptor
for archive in libraptor_ir.a libraptor_wings.a; do
  [ -f "$raptor/target/release/$archive" ] || { echo "prepare_headers.sh: $raptor/target/release/$archive is missing; build raptor's IR and wings crates in release first" >&2; exit 1; }
done
for id in $embedding; do
  ir=$out/$id/ir
  rm -rf "$ir"; mkdir -p "$ir/target/release"
  folders=$(awk '$1 == "tree" && $2 == "ir" { print $3 }' "backends/$id/inputs.txt")
  [ -n "$folders" ] || { echo "prepare_headers.sh: backends/$id/inputs.txt states no \`tree ir\` line" >&2; exit 1; }
  for folder in $folders; do
    case $folder in raptor/*) ;; *) echo "prepare_headers.sh: the ir tree line $folder of backends/$id/inputs.txt is not in the raptor checkout" >&2; exit 1 ;; esac
    inside=${folder#raptor/}
    mkdir -p "$ir/$(dirname "$inside")"
    cp -R "../$folder" "$ir/$inside"
  done
  cp "$raptor/target/release/libraptor_ir.a" "$raptor/target/release/libraptor_wings.a" "$ir/target/release/"
  echo "ir $(find "$ir" -type f | wc -l | tr -d ' ') $(find "$ir" -type f -print0 | xargs -0 cat | wc -c | tr -d ' ')"
done
