#!/bin/sh
# The isolation proof of the backend libraries: each library is built from what its inputs.txt states and from nothing else, an
# edit outside those inputs changes nothing of it, and one folder rebuilds it to the same bytes. Three legs per backend named:
#
#   sh ci/isolation.sh <backend id>...        e.g. sh ci/isolation.sh cpu embedded_c
#
# Everything runs over COPIES: the repository and its siblings aether, eagle and raptor (RAPTOR names the last; default ../raptor)
# are copied into ISOLATION_ROOT (default: a new folder under TMPDIR; a folder given again is updated, and its builds are reused),
# raptor's contract archives are built there, and each backend is built in folders of its own (ISOLATION_ROOT/target/<id>, build/<id>),
# so every file of that folder belongs to the one library. The checkouts are never edited. Needs CXX and cargo; JOBS (default 2).
# Nothing here knows where cargo places things inside a target folder: each build prints its messages (--message-format=json)
# and components/toolkit/examples/read_set.rs (`read_set says`) names from them, with `cargo metadata`, every build script's
# out folder and every file a compile wrote.
#
# Leg 1, READ SET within the stated inputs, for the reads that leave a trace: every compiler dependency file (*.d) beside a file
# a compile wrote, every `rerun-if-changed` of every build script run, every compiler dependency file in the scripts' out
# folders. components/toolkit/examples/read_set.rs runs it: every path is resolved (links followed) and held
# against the resolved plain files of the expansion the identity hashes, so a read through a link lands where the link points
# and a stated link to an unstated file is RED by name; a path outside the copies and under no system root (the Rust
# toolchain, CARGO_HOME, the C++ compiler's prefix, the CUDA toolkit's prefix, /usr, /Library, /Applications, /System, /opt) is RED, so a read of the real
# checkouts is caught. It also holds the ENVIRONMENT names the build read (rustc's `# env-dep:` records, the scripts'
# `rerun-if-env-changed`) to the ones the identity reads: the names cargo sets, CXX when the list states a runtime group, and the names an `env` line of the
# list states (the variable's value is a word, or the names find a tool whose version is a word).
# Then the backend crate is compiled with `-D unused-crate-dependencies`: a crate its Cargo.toml declares and its source never
# names is RED. Not vacuous: RED when the read set lacks the backend's own src/lib.rs, when cargo stated no build script
# run or printed no line of a run (every script is run again for this leg: cargo prints a run's lines, with -vv, only when the
# script runs), or when the expansion is empty. Not seen: a read that leaves no trace (leg 1b).
#
# Leg 2, EDIT OUTSIDE, NOTHING MOVES; EDIT INSIDE, IT MOVES. Measured: the SHA-256 of the built library file and the identity the
# build wrote (out/identity.txt of the backend crate), before and after. One file of each class outside the library's expansion
# gets one appended line: each other backend's tools.json, the src/lib.rs of each aether writer crate (rs/writer_*) the list does
# not state, and eagle/eagle/door/device/Gemm.cpp when the expansion does not hold it; the library is rebuilt and both values
# must be unchanged. Then the library's own facts/tools.json (embedded by include_str!) gets one appended newline: both values
# must change. Not vacuous: each edited file is checked to lie outside (or inside) the expansion before it is edited, RED when a
# class found no file, and the inside edit proves the measurement sees a change of the library.
#
# Leg 3, SAME FOLDER, SAME BYTES: after the inside edit is reverted and the library rebuilt in the same folder, the SHA-256 and
# the identity equal the first build's. Not vacuous: the build in between (leg 2's inside edit) differed from the first.
#
# Leg 1b, UNTRACED READS: every file of the four copies outside the expansion (every one, by the list the read-set leg wrote;
# build outputs and .git aside) gets one appended newline at once; every package with a build script is cleaned by cargo
# (cargo clean -p), so each script is compiled and run again, and the library is rebuilt. Its SHA-256, its identity and the
# digest of every file its build scripts wrote (their out folders, as cargo states them) must equal the first build's: a build script that read an outside file with
# no trace, whether its bytes reach the library or only its out folder, moves one of them. The copies are then restored. Not
# vacuous: RED when no outside file was found or when the rebuild compiled fewer build scripts anew than ran before. Not seen: an untraced read whose bytes
# change nothing written (a read that only decides), and reads in rustc beyond its dependency file. A trace of the whole build's
# system calls (every path opened, held to the expansion) is the proof of those, and needs a Linux machine (strace).
#
# The last line names the legs per backend: GREEN or RED. Exit status non-zero when any leg is red.
set -u
repo=$(cd "$(dirname "$0")/.." && pwd) || exit 2
siblings=$(dirname "$repo")
raptor_src=${RAPTOR:-$siblings/raptor}
[ $# -gt 0 ] || { echo "usage: sh ci/isolation.sh <backend id>..."; exit 2; }
: "${CXX:?set CXX to the C++ compiler of the runtime of the libraries}"
JOBS=${JOBS:-2}
root=${ISOLATION_ROOT:-$(mktemp -d "${TMPDIR:-/tmp}/isolation.XXXXXX")}
mkdir -p "$root" && root=$(cd "$root" && pwd -P) || exit 2
case $(uname -s) in Darwin) ext=dylib ;; *) ext=so ;; esac
red=; green=

# copy <source> <name>: the files of a checkout, never its build outputs. By content, and a file rewritten takes the time of the
# copy: a copy that restored an older file with its older time would leave cargo's last build standing over the new text.
copy() {
  rsync -rlp --checksum --delete --exclude .git --exclude target/ --exclude /dist/ --exclude /binding/build/ --exclude __pycache__/ "$1/" "$root/$2/"
}
copies() { copy "$repo" aerie && copy "$siblings/aether" aether && copy "$siblings/eagle" eagle && copy "$raptor_src" raptor; }
copies || exit 2
cargo build -q --release -j "$JOBS" --manifest-path "$root/raptor/Cargo.toml" -p raptor_ir -p raptor_wings -p raptor_support ||
  { echo "RED: the contract archives do not build in $root/raptor"; exit 1; }
cd "$root/aerie" || exit 2
. ./ci/backends.sh
CARGO_TARGET_DIR=$root/target/tools cargo build -q --release -p toolkit --example read_set || exit 1
read_set=$root/target/tools/release/examples/read_set
metadata=$root/metadata.json
cargo metadata -q --format-version 1 >"$metadata" || exit 1
sysroot=$(rustc --print sysroot)
cxx_prefix=$(dirname "$(dirname "$(command -v "$CXX")")")
cxx_real=$(cd "$cxx_prefix" && pwd -P)
# the CUDA toolkit, found as the cuda library's `env HAWK_NVCC HAWK_DEVICE_COMPILER PATH finds compiler` finds it (its version is
# a word of the identity, as CXX's is): its headers are the machine's, like the C++ compiler's
toolkit_prefix=; toolkit_real=
nvcc_found=${HAWK_NVCC:-$(command -v nvcc 2>/dev/null)}
if [ "${HAWK_DEVICE_COMPILER:-}" != nvrtc ] && [ -n "$nvcc_found" ]; then
  toolkit_prefix=$(dirname "$(dirname "$nvcc_found")")
  toolkit_real=$(cd "$toolkit_prefix" && pwd -P)
fi
system_roots="$sysroot ${CARGO_HOME:-$HOME/.cargo} $HOME/.rustup $cxx_prefix $cxx_real $toolkit_prefix $toolkit_real /usr /Library /Applications /System /opt"

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -c1-64; }
# folders <id> <command>...: the command with cargo's folders for <id>: its target folder and a build folder of its own apart
# from it, so that every run also proves the legs find nothing by a place inside the target folder
folders() { folders_id=$1; shift; CARGO_TARGET_DIR=$root/target/$folders_id CARGO_BUILD_BUILD_DIR=$root/build/$folders_id "$@"; }
# says <id> <package> <what>: what cargo said of the last build of <id> (read_set says): the out folder of the package's build
# script run (out) or the files its compile wrote (file); nothing here knows where cargo places things
says() { awk -v what="$3" -v package="$2" '$1 == what && $2 == package { sub(/^[^ ]+ [^ ]+ /, ""); print }' "$root/says_$1.txt"; }
# build <id>: builds the library; prints "<sha256> <identity>" of what it built, or one RED line saying what failed
build() {
  built_name=$(backend_library "$1")
  # -vv: cargo prints the lines of each build script that runs, `[<package> <version>] cargo::...`, beside its messages
  folders "$1" cargo build -vv --release -j "$JOBS" --message-format=json -p "${built_name}_door" \
    >"$root/messages_$1.json" 2>"$root/build_$1.log" ||
    { echo "RED: $1 does not build: $(tail -3 "$root/build_$1.log" | tr '\n' ' ')"; return 1; }
  "$read_set" says "$root/messages_$1.json" "$metadata" >"$root/says_$1.txt" || { echo "$(cat "$root/says_$1.txt")"; return 1; }
  built_out=$(says "$1" "$built_name" out)
  [ -f "$built_out/identity.txt" ] ||
    { echo "RED: $1 built, but its identity file was not found at ${built_out:-<no build script run of $built_name stated>}/identity.txt"; return 1; }
  built_file=$(says "$1" "${built_name}_door" file | grep "\.$ext\$")
  [ -f "$built_file" ] || { echo "RED: $1 built, but cargo stated no loadable object of ${built_name}_door"; return 1; }
  echo "$(sha "$built_file") $(cat "$built_out/identity.txt")"
}
# append <file> <text>: one line at the end of a file of the copy
append() { printf '%s\n' "$2" >>"$1"; }

# rerun_scripts <id>: every package of the last build of <id> with a build script is cleaned by cargo (cargo clean -p), so the
# next build compiles and runs each script again
rerun_scripts() {
  for package in $(awk '$1 == "out" { print $2 }' "$root/says_$1.txt" | LC_ALL=C sort -u); do
    folders "$1" cargo clean -q --release -p "$package" || return 1
  done
}

leg_read_set() { # <id>
  name=$(backend_library "$1")
  # cargo prints a script's lines only when it runs: the leg reads a build in which every build script ran
  rerun_scripts "$1" || return 1
  rebuilt=$(build "$1") || { echo "$rebuilt (with every build script run again)"; return 1; }
  "$read_set" "$root" "$1" "$name" "$root/messages_$1.json" "$system_roots" "$root/stated_$1.txt" "$metadata" || return 1
  folders "$1" cargo rustc -q --release -j "$JOBS" -p "$name" --lib -- -D unused-crate-dependencies \
    >"$root/edges_$1.log" 2>&1 || { grep -E "^error" "$root/edges_$1.log" | head -4; echo "RED: $1 declares a crate it never names"; return 1; }
  echo "edges: every crate $name declares is named by its source"
}

leg_moves() { # <id> <first build>
  base=$2; stated=$root/stated_$1.txt; outside=
  for other in $(backend_ids | grep -vx "$1"); do outside="$outside aerie/backends/$other/facts/tools.json"; done
  for arm in "$root"/aether/rs/writer_*; do outside="$outside aether/rs/${arm##*/}/src/lib.rs"; done
  outside="$outside eagle/eagle/door/device/Gemm.cpp"
  edited=0
  for file in $outside; do
    if grep -qx "$root/$file" "$stated" || grep -q "^$root/${file%/src/lib.rs}/" "$stated"; then continue; fi
    cp "$root/$file" "$root/$file.isolation" && append "$root/$file" "// isolation: an edit outside the inputs" || return 1
    edited=$((edited + 1)); echo "edited outside: $file"
  done
  [ "$edited" -ge 3 ] || { echo "RED: $edited files outside the inputs of $1 were found to edit (want one per class)"; return 1; }
  after=$(build "$1") || { echo "$after (after the edits outside)"; return 1; }
  for file in $outside; do [ ! -f "$root/$file.isolation" ] || mv "$root/$file.isolation" "$root/$file"; done
  [ "$after" = "$base" ] || { echo "RED: an edit outside the inputs of $1 moved it: $base -> $after"; return 1; }
  echo "outside: $edited files edited, $1 unchanged: $after"
  own=aerie/backends/$1/facts/tools.json
  grep -qx "$root/$own" "$stated" || { echo "RED: $own is not a stated input of $1"; return 1; }
  cp "$root/$own" "$root/$own.isolation" && append "$root/$own" "" || return 1
  inside=$(build "$1") || { echo "$inside (after the edit inside)"; return 1; }
  mv "$root/$own.isolation" "$root/$own"
  [ "${inside%% *}" != "${base%% *}" ] || { echo "RED: an edit of $own did not move the bytes of $1"; return 1; }
  [ "${inside#* }" != "${base#* }" ] || { echo "RED: an edit of $own did not move the identity of $1"; return 1; }
  echo "inside: $own moved $1: $base -> $inside"
}

# out_digest <id>: one digest over every file the library's build scripts wrote, by package and path within its out folder
out_digest() {
  awk '$1 == "out" { print $2 }' "$root/says_$1.txt" | LC_ALL=C sort -u | while IFS= read -r package; do
    (cd "$(says "$1" "$package" out)" && find . -type f | LC_ALL=C sort | while IFS= read -r file; do
      printf '%s %s %s\n' "$(sha "$file")" "$package" "$file"; done)
  done | sha /dev/stdin
}

leg_untraced() { # <id> <first build>
  before=$(out_digest "$1")
  find "$root/aerie" "$root/aether" "$root/eagle" "$root/raptor" -type f ! -path '*/target/*' ! -path '*/.git/*' \
    | LC_ALL=C sort >"$root/all_$1.txt"
  LC_ALL=C sort "$root/stated_$1.txt" | LC_ALL=C comm -23 "$root/all_$1.txt" - >"$root/outside_$1.txt"
  edited=$(grep -c . "$root/outside_$1.txt")
  [ "$edited" -gt 0 ] || { echo "RED: no file outside the inputs of $1 was found"; return 1; }
  while IFS= read -r file; do printf '\n' >>"$file"; done <"$root/outside_$1.txt"
  scripts=$(awk '$1 == "out" { print $2 }' "$root/says_$1.txt" | LC_ALL=C sort -u | grep -c .)
  rerun_scripts "$1" || return 1
  after=$(build "$1"); built=$?
  rerun=$(grep -c '^compiled ' "$root/says_$1.txt")
  outputs=$(out_digest "$1")
  copies || return 1
  [ "$built" = 0 ] || { echo "$after (with every outside file edited)"; return 1; }
  [ "$rerun" -gt 0 ] && [ "$rerun" -ge "$scripts" ] || { echo "RED: the rebuild ran $rerun of $scripts build scripts"; return 1; }
  [ "$after" = "$2" ] || { echo "RED: an untraced read moved $1: $2 -> $after"; return 1; }
  [ "$outputs" = "$before" ] || { echo "RED: an untraced read changed what the build scripts of $1 wrote: $before -> $outputs"; return 1; }
  echo "untraced: $edited of $(grep -c . "$root/all_$1.txt") files outside the inputs edited at once, $rerun build scripts run again; $1 and its build scripts' output unchanged"
}

leg_same_bytes() { # <id> <first build>
  again=$(build "$1") || { echo "$again (after the revert)"; return 1; }
  [ "$again" = "$2" ] || { echo "RED: the same folder rebuilt $1 to other bytes: $2 -> $again"; return 1; }
  echo "same folder: $1 rebuilt after an edit and its revert: $again"
}

for id in "$@"; do
  [ -f "backends/$id/inputs.txt" ] || { echo "RED: no backend $id"; red="$red $id"; continue; }
  echo "== $id"
  first=$(build "$id") || { echo "$first"; red="$red $id"; continue; }
  echo "built: $first"
  for leg in read_set moves same_bytes untraced; do
    if "leg_$leg" "$id" "$first"; then green="$green $id:$leg"; else red="$red $id:$leg"; fi
  done
done
echo "GREEN:$green"; [ -z "$red" ] || echo "RED:$red"
[ -z "$red" ]
