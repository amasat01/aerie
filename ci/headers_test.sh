#!/bin/sh
# Self-test of the header trees: for every backend that embeds headers, each aether, eagle or plugin header that the sources of the
# crates it depends on (the writers' and the lowering's) can write as an include line is in the tree its headers.sh stages, and each
# aether crate the backend's manifest depends on is a `crate` line of its inputs.txt (the library's identity). A scan folder that does
# not exist is refused by name. The crates are read from backends/<id>/Cargo.toml, never from the list under test.
# Usage: sh ci/headers_test.sh <aether checkout> <eagle checkout>   (run from the repository root; prints one line and exits 0 when all hold)
cd "$(dirname "$0")/.." || exit 2
aether=$1; eagle=$2
[ -n "$eagle" ] || { echo "usage: sh ci/headers_test.sh <aether checkout> <eagle checkout>" >&2; exit 2; }
scratch=$(mktemp -d "${TMPDIR:-/tmp}/headers_test.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
rows=0
for script in backends/*/headers.sh; do
  id=$(basename "$(dirname "$script")")
  crates=$(sed -n 's|^[a-z_]* = { path = "../../../aether/\(rs/[a-z_]*\)".*|\1|p' "backends/$id/Cargo.toml")
  for crate in $crates; do
    grep -qx "crate aether/$crate" "backends/$id/inputs.txt" || { echo "FAIL: $id depends on aether/$crate, which backends/$id/inputs.txt does not state as a crate"; exit 1; }
    rows=$((rows + 1))
  done
  sh "$script" "$scratch/$id" "$aether" "$eagle" >"$scratch/$id.log" 2>&1 || { cat "$scratch/$id.log"; echo "FAIL: $script"; exit 1; }
  sources="components/lowering/src"
  for crate in $crates; do sources="$sources $aether/$crate/src"; done
  includes=$(find $sources -name '*.rs' -print0 | xargs -0 cat | sed 's/\\"/"/g' \
    | grep -oE '#include [<"](aether|eagle|plugin)/[^>"]+[>"]' | sed -E 's/#include [<"]([^>"]+)[>"]/\1/' | sort -u)
  for header in $includes; do
    [ -f "$scratch/$id/aether/$header" ] || [ -f "$scratch/$id/eagle/$header" ] || { echo "FAIL: $id writes #include <$header> into a unit, and its staged trees lack it"; exit 1; }
    rows=$((rows + 1))
  done
done
printf 'crate "aether/rs/no_such_crate"\n' | sed 's/crate "\(.*\)"/crate \1/' >"$scratch/missing.txt"
cards=$(ls -d ../raptor/rs/wings/cards/cpu)
if refusal=$(sh ci/headers.sh "$scratch/missing.txt" "$aether" "$eagle" "$cards" "$scratch/out" 2>&1); then
  echo "FAIL: a scan folder that does not exist was not refused"; exit 1
fi
echo "$refusal" | grep -q "no_such_crate" || { echo "FAIL: the refusal does not name the missing crate: $refusal"; exit 1; }
echo "$rows rows hold: every include a backend's writers can write is staged, every crate it depends on is in its identity, a missing scan folder is refused by name"
