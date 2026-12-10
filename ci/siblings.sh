#!/bin/sh
# The release's view of the sibling repositories: the tags named by ci/siblings.lock (one `<name> <tag>` line per sibling).
# Usage: sh ci/siblings.sh get <name> [lock file]     print the tag the lock file names for <name>
#        sh ci/siblings.sh check [lock file]          stop, naming it, unless every sibling has exactly one well-formed tag line
#                                                     and that tag exists in the sibling's repository
# The default lock file is ci/siblings.lock. SIBLINGS_URL (default https://github.com/amasat01) is the folder of the repositories.
set -eu
cd "$(dirname "$0")/.."
siblings="raptor aether eagle"
base=${SIBLINGS_URL:-https://github.com/amasat01}

fail() { echo "ci/siblings.sh: $*" >&2; exit 1; }

# the tag of sibling $1 in lock file $2; stops unless the file holds exactly one line for it and the tag has release form
tag_of() {
  found=$(awk -v n="$1" '$1 == n && NF == 2 { print $2 }' "$2")
  [ "$(printf '%s\n' "$found" | grep -c .)" -eq 1 ] || fail "$2 needs exactly one '$1 <tag>' line"
  printf '%s\n' "$found" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+(rc[0-9]+)?$' || fail "$2: '$found' is not a release tag of $1 (vX.Y.Z or vX.Y.ZrcN)"
  echo "$found"
}

case ${1:-} in
  get) [ $# -ge 2 ] || fail "usage: get <name> [lock file]"; tag_of "$2" "${3:-ci/siblings.lock}" ;;
  check)
    lock=${2:-ci/siblings.lock}
    [ -f "$lock" ] || fail "$lock does not exist"
    for name in $siblings; do
      tag=$(tag_of "$name" "$lock")
      [ -n "$(git ls-remote --tags "$base/$name" "refs/tags/$tag")" ] || fail "$lock names $name $tag, which does not exist in $base/$name"
      echo "$name $tag"
    done ;;
  *) fail "usage: get <name> [lock file] | check [lock file]" ;;
esac
