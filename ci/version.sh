#!/bin/sh
# The one owner of the version of every wheel and every manifest.
# Usage: sh ci/version.sh          print the version
#        sh ci/version.sh stamp    also write it to ci/VERSION, which a source tarball carries
# The version comes from the nearest tag matching ${TAG_PREFIX:-v}<major>.<minor>.<patch>: on the tagged commit itself it is the tag without its
# prefix (v0.8.1 gives 0.8.1); N commits after it, it is the next patch number with .dev<N> (0.8.2.dev3). With no such tag
# reachable it is 0.8.0.dev<N>, N being the commit count of the branch. TAG_PREFIX is the one place a later family of tags for
# one wheel would enter. Without a usable git history (a tarball, a shallow clone) the stamped ci/VERSION is read; with
# neither this stops, by name. AERIE_TEST_DEV_NUMBER replaces N, and makes the version a .dev one; it exists only for the
# clean-install test, which needs a newer build.
cd "$(dirname "$0")/.." || exit 2
prefix=${TAG_PREFIX:-v}
complete_history() {
  git ls-files --error-unmatch ci/version.sh >/dev/null 2>&1 \
    && [ "$(git rev-parse --is-shallow-repository)" = false ]
}
if [ -z "$AERIE_TEST_DEV_NUMBER" ] && ! complete_history; then
  if [ -f ci/VERSION ]; then
    cat ci/VERSION
    exit 0
  fi
  echo "ci/version.sh: no complete git history of this folder and no ci/VERSION; run 'sh ci/version.sh stamp' where the history exists" >&2
  exit 1
fi
tag=$(git describe --tags --abbrev=0 --match "${prefix}[0-9]*.[0-9]*.[0-9]*" 2>/dev/null || true)
if [ -n "$tag" ]; then
  base=${tag#"$prefix"}
  n=$(git rev-list --count "$tag..HEAD")
  # the next patch number: a build after a release is newer than the release
  next=$(echo "$base" | awk -F. '{ printf "%s.%s.%d", $1, $2, $3 + 1 }')
else
  next=0.8.0
  n=$(git rev-list --count HEAD)
fi
if [ -n "$AERIE_TEST_DEV_NUMBER" ]; then
  version=$next.dev$AERIE_TEST_DEV_NUMBER
elif [ "$n" -eq 0 ] && [ -n "$tag" ]; then
  version=$base
else
  version=$next.dev$n
fi
[ "$1" != stamp ] || echo "$version" >ci/VERSION
echo "$version"
