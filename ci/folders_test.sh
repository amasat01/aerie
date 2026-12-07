#!/bin/sh
# Self-test of the `folders` leg of ci/gate.sh in a temporary copy of the backend folders (never in the tree): the copy as it is
# is green, and a planted file in one backend that names a path of another makes the leg RED with that file and line.
# Prints one line and exits 0 when both hold.
cd "$(dirname "$0")/.." || exit 2
copy=$(mktemp -d "${TMPDIR:-/tmp}/folders_test.XXXXXX")
trap 'rm -rf "$copy"' EXIT
mkdir "$copy/ci"
cp ci/gate.sh ci/backends.sh "$copy/ci/"
for manifest in backends/*/aerie.json; do
  mkdir -p "$copy/$(dirname "$manifest")"
  cp "$manifest" "$copy/$manifest"
done
first=$(sh -c '. ./ci/backends.sh; backend_ids' | sed -n 1p)
second=$(sh -c '. ./ci/backends.sh; backend_ids' | sed -n 2p)
cd "$copy" || exit 2
git init -q . && git add -A
clean=$(FOLDERS_SELF_TEST=1 sh ci/gate.sh folders 2>&1) || { echo "FAIL: the leg is red on a copy that holds only manifests: $clean"; exit 1; }
printf 'first line\nsee backends/%s/facts for the table\n' "$second" >"backends/$first/planted.txt"
git add -A
red=$(FOLDERS_SELF_TEST=1 sh ci/gate.sh folders 2>&1) && { echo "FAIL: the leg stayed green with a planted file"; exit 1; }
echo "$red" | grep -q "backends/$first/planted.txt:2:" || { echo "FAIL: the red does not name the planted file and line: $red"; exit 1; }
echo "a planted reference is red with its file and line, the clean copy is green"
