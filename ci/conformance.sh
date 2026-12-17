#!/bin/sh
# One conformance entry per backend: every folder of backends/ (a folder holding aerie.json) is built into dist/ by ci/dist.sh and is
# checked here against the same door contract, selected by its manifest and by nothing else.
# What the library must carry (the runtime door) is read from its manifest source and the machine, never from the built library or its manifest.
# Usage: sh ci/conformance.sh [dist folder (default dist)] [build folder (default target/conformance)]
# Environment: AERIE_EAGLE_SRC (the eagle source root: the runtime door's header), RAPTOR (the raptor checkout, default ../raptor, with
# raptor_wings built: the gate's contract libraries), CC (default cc).
# The checks every backend must pass on any machine: its manifest (name, door number, version, library, facts), its exports (exactly
# the door's), the entry table through the loader (open, name, identity, the wrong door number and contract version refused by name),
# the target it serves answered and every other refused naming the library and the target it serves, the data documents it ships, its
# machine stated, and the runtime door's own answer when the library must carry one. A check that needs the backend's machine (a device,
# its tools, a device runtime built with a toolkit) is a `NOT RUN: <reason>` row, counted apart from the passes.
# Each backend ends in one line `<backend>: <n> passed, <m> failed, <k> not run (<checks>)`; the exit status is non-zero on any failure.
cd "$(dirname "$0")/.." || exit 2
. ./ci/export_rules.sh
. ./ci/backends.sh
: "${AERIE_EAGLE_SRC:?set AERIE_EAGLE_SRC to the eagle source root: the runtime door header names the functions a runtime exports}"
raptor=${RAPTOR:-../raptor}
wings=$raptor/target/release/libraptor_wings.a
[ -f "$wings" ] || { echo "RED: $wings is not built (cargo build --release -p raptor_ir -p raptor_wings in $raptor)"; exit 2; }
dist=${1:-dist}
build=${2:-target/conformance}
CC=${CC:-cc}
case $(uname -s) in Darwin) ext=dylib; shared=-dynamiclib; syslibs=-lm ;; *) ext=so; shared=-shared; syslibs='-lm -ldl -lpthread' ;; esac
mkdir -p "$build" || exit 2
cargo build -q --release -j 2 -p aerie_manifest || { echo "RED: build of the manifest checks"; exit 2; }
inc="-Icontract -I$raptor/rs/ir/include -I$AERIE_EAGLE_SRC"
# a library of another door number and one of another contract version: the loader refuses both by name
# the backend folder of a library of door number 1
mkdir -p "$build/abi1"
printf '{"name": "abi1", "version": "0.0.0", "door": 1, "targets": []}\n' > "$build/abi1/aerie.json"
$CC $shared -fPIC -std=c11 $inc -o "$build/abi1/libaerie_abi1.$ext" binding/fixture/abi1.c || { echo "RED: fixture abi1"; exit 2; }
# a backend folder named otherwise than its manifest, whose library writes the replies that break each rule of the door
mkdir -p "$build/fixture_replies"
printf '{"name": "replies", "version": "0.0.0", "door": %s, "targets": []}\n' "$(sed -n 's/^#define OB_ABI \([0-9]*\).*/\1/p' contract/aerie.h)" > "$build/fixture_replies/aerie.json"
$CC $shared -fPIC -std=c11 -Wall -Wextra $inc -o "$build/fixture_replies/libaerie_replies.$ext" binding/fixture/replies.c || { echo "RED: fixture replies"; exit 2; }
$CC -std=c11 -Wall -Wextra $inc -o "$build/conformance" ci/conformance.c loader/loader.c target/release/libaerie_manifest.a "$wings" $syslibs \
  || { echo "RED: ci/conformance.c did not build"; exit 2; }
# the door-number row fails by its own name when its fixture folder is not given
missing=$("$build/conformance" "$build/abi1" 0 0 "" "$build/fixture_replies" "$build/units_none" 2>&1 | grep -c '^FAIL a library of another door number is refused by name')
[ "$missing" -eq 1 ] || { echo "RED: the door-number row did not fail by name when its fixture folder was not given"; exit 2; }

door=$(sed -n 's/^#define OB_ABI \([0-9]*\).*/\1/p' contract/aerie.h)
version=$(sh ci/version.sh)
door_major=$(sed -n 's/^#define EG_DOOR_VERSION_MAJOR \([0-9]*\).*/\1/p' "$AERIE_EAGLE_SRC/eagle/door/eg_door.h")
[ -n "$door_major" ] || { echo "RED: no EG_DOOR_VERSION_MAJOR in $AERIE_EAGLE_SRC/eagle/door/eg_door.h"; exit 2; }
door_functions=$(grep -oE '^eg_status +eg_[a-z0-9_]+\(' "$AERIE_EAGLE_SRC/eagle/door/eg_door.h" | sed -E 's/.*(eg_[a-z0-9_]+)\(/\1/')
rows=$build/rows.txt
# one row of the shell checks: status (PASS, FAIL or NOT RUN), the check and, unless it passed, why
row() { if [ -z "$3" ]; then echo "$1 $2"; else echo "$1 $2: $3"; fi >>"$rows"; }
# passes when the command $3 prints nothing; else fails with what it printed
expect_none() { found=$(eval "$3"); if [ -z "$found" ]; then row PASS "$2"; else row FAIL "$2" "$(echo "$found" | tr '\n' ' ')"; fi; }

status=0
identities=$build/identities.txt; : >"$identities"
for id in $(backend_ids); do
  name=$(backend_library "$id")
  folder=$dist/$name
  library=$folder/lib$name.$ext
  : >"$rows"
  if [ ! -f "$library" ] || [ ! -f "$folder/aerie.json" ]; then
    row FAIL "the built folder $folder holds the library and its manifest" "run ci/dist.sh"
  else
    manifest=$folder/aerie.json
    # whether the library has the runtime door comes from its manifest source and the machine (backend_runtime_expected), not from the
    # manifest or the library under test; the manifest and the library are both held to it
    runtime=0; [ "$(backend_runtime_expected "$id")" = yes ] && runtime=1
    stated=no; grep -q '"runtime"' "$manifest" && stated=yes
    expect_none "$id" "the manifest states a runtime door exactly when the library must carry one" "[ \"$stated\" = \"$([ $runtime -eq 1 ] && echo yes || echo no)\" ] || echo 'the manifest states a runtime: $stated, the library must carry one: $runtime'"
    [ "$runtime" -eq 0 ] || expect_none "$id" "the manifest names the runtime door version of the runtime header" "grep -c '\"runtime\": \"eagle-door/$door_major\"' $manifest | grep -vx 1"
    device=0; grep -q '"device": true' "$manifest" && device=1
    expect_none "$id" "the manifest names the backend as its folder does" "sed -n 's/^  \"name\": \"\(.*\)\",\$/\1/p' $manifest | grep -vx '$id'"
    expect_none "$id" "the manifest states door number $door and version $version" "grep -c '\"door\": $door,' $manifest | grep -vx 1; grep -c '\"version\": \"$version\"' $manifest | grep -vx 1"
    expect_none "$id" "the library ships its data files" "[ -n \"\$(ls $folder/facts 2>/dev/null)\" ] || echo 'no facts folder'"
    got=$(defined_names "$library")
    want=aerie_v1
    [ "$runtime" -eq 0 ] || want=$(printf 'aerie_v1\n%s\n' "$door_functions")
    expect_none "$id" "the exports are exactly the door's" "echo '$got' | export_differences '$want'"
    expect_none "$id" "no threading or CUDA runtime is needed or exported" "{ echo '$got'; undefined_names $library; } | openmp_symbols; needed_names $library | forbidden_needed; echo '$got' | cuda_symbols"
    if [ "$(backend_runtime "$id")" = built ] && [ "$runtime" -eq 0 ]; then
      row "NOT RUN" "the device runtime door of the library" "built without a CUDA toolkit: the manifest states no runtime"
    fi
    if [ "$device" -eq 1 ]; then
      row "NOT RUN" "device rows of the door" "need a CUDA device (the binding's device rows)"
    fi
    rm -rf "$build/units_$id"
    "$build/conformance" "$folder" "$runtime" "$device" "$build/abi1" "$build/fixture_replies" "$build/units_$id" >>"$rows" 2>&1 \
      || [ "$?" -eq 1 ] || row FAIL "the conformance program ran" "it stopped before its checks"
  fi
  sed -n "s/^IDENTITY /$id /p" "$rows" >>"$identities"
  sed -e '/^PASS /d' -e '/^IDENTITY /d' "$rows" | sed -e "s/^/$id: /"
  passed=$(grep -c '^PASS ' "$rows"); failed=$(grep -c '^FAIL ' "$rows"); notrun=$(grep -c '^NOT RUN ' "$rows")
  checks=$(sed -n 's/^NOT RUN \([^:]*\):.*/\1/p' "$rows" | paste -sd';' - | sed 's/;/; /g')
  echo "$id: $passed passed, $failed failed, $notrun not run (${checks:-none})"
  [ "$failed" -eq 0 ] && [ "$passed" -gt 0 ] || status=1
done
# the identity names the build of one library: two libraries of this tree that answer the same one name no build
same=$(awk '{ print $2 }' "$identities" | sort | uniq -d)
[ -z "$same" ] || { echo "RED: two libraries answer the identity $same"; status=1; }
echo "identities: $(awk '{ print $2 }' "$identities" | sort -u | grep -c .) distinct of $(grep -c . "$identities") libraries"
[ "$status" -eq 0 ] || echo "RED: conformance"
exit $status
