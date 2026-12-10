#!/bin/sh
# The gate of the AERIE libraries (components/lowering and every folder of backends/) and the tools that prove them. Usage: sh ci/gate.sh [leg ...]   (no argument: every leg, in this order)
#   fmt clippy test exports conformance binding floor abi wheels ruff cformat tidy words folders
# Environment: PYTHON (the interpreter the binding is built for; the binding leg is red without it), AERIE_EAGLE_SRC (the eagle source root; every leg that builds is red without it), CXX (the C++ compiler of the cpu library's runtime), CLANG_TIDY (the clang-tidy
# program; the tidy leg is RED without it), the cformat leg skips, saying so, unless clang-format is major version 23, PYTHON_FLOOR and FLOOR_INCLUDE (a Python 3.12 interpreter with NumPy and its headers; the floor leg
# skips, saying so, when the interpreter is absent; the default is the macOS command line tools' one). The siblings ../raptor and ../aether are inputs (RAPTOR names the first);
# every leg that builds first builds the contract's static libraries in it (raptor_ir, raptor_wings, raptor_support; a no-op when current), so no prior build is needed.
# Eagle source root (AERIE_EAGLE_SRC), the one input of the runtime: a checkout of eagle that holds eagle/door/ (the door's header, its source
# list sources.txt and its sources) and plugin/ (the DLPack header). The cpu library is built from its host group, the binding is compiled against its header,
# and the libraries embed the headers it holds. The binding and tidy legs refuse by name a root that lacks one of eagle/door/eg_door.h, eagle/door/sources.txt
# and plugin/dlpack.h. The build also needs CXX (a C++23 compiler; the cpu library links no threading runtime: the exports leg refuses one)
# and the raptor sibling's cpu facts and host door rows (RAPTOR);
# no prebuilt door library is an input. The cuda library also embeds the door's device group when the machine has a CUDA toolkit (nvcc: HAWK_NVCC or PATH; see the header of
# backends/cuda/build.rs); without one it is built without the door, and the exports leg prints which mode it checked.
# AERIE_SANITIZE=thread builds the binding and the cpu library's C and C++ objects with ThreadSanitizer (the binding and wheels legs, run
# by a ThreadSanitizer interpreter: hawk's tests/sanitize/tsan_ft.sh); the Rust code stays uninstrumented, and no other value is accepted.
# Each leg prints what it examined and is RED when it examined nothing. The exit status is non-zero when any leg is red.
cd "$(dirname "$0")/.." || exit 2
. ./ci/backends.sh
JOBS=${JOBS:-2}
out=$(mktemp "${TMPDIR:-/tmp}/gate.XXXXXX")
trap 'rm -f "$out" "$out".*' EXIT
CFILES=$(git ls-files loader contract binding/template | grep -E '\.(c|h)$')

# A library that embeds headers (its folder holds headers.sh) embeds them from folders its build names (AERIE_<BACKEND>_<TREE>_HEADERS,
# TREE being each folder prepare_headers.sh writes for it: aether, eagle, facts, ir and any the backend adds). This gate prunes them from the
# checkouts named by AERIE_AETHER_SRC (the aether checkout) and AERIE_EAGLE_SRC (the eagle checkout that holds eagle/door and plugin/)
# into target/headers, and exports those variables; a leg that builds is red without the two.
# builds the contract's static libraries in the raptor sibling (a no-op when current): the header step copies them and the binding links them
contract_libraries() {
  cargo build --release -j "$JOBS" --manifest-path "${RAPTOR:-../raptor}/Cargo.toml" -p raptor_ir -p raptor_wings -p raptor_support >"$out" 2>&1 \
    || { grep -E "^error" "$out" | head -3; echo "RED: build of the contract libraries in ${RAPTOR:-../raptor}"; return 1; }
}

build_env() {
  [ -z "$AERIE_CPU_AETHER_HEADERS" ] || return 0
  [ -n "$AERIE_AETHER_SRC" ] && [ -n "$AERIE_EAGLE_SRC" ] || { echo "RED: AERIE_AETHER_SRC and AERIE_EAGLE_SRC name the checkouts whose headers the libraries embed"; return 1; }
  contract_libraries || return 1
  sh ci/prepare_headers.sh target/headers "$AERIE_AETHER_SRC" "$AERIE_EAGLE_SRC" >"$out.headers" 2>&1 || { tail -3 "$out.headers"; echo "RED: ci/prepare_headers.sh"; return 1; }
  cat "$out.headers"
  for id in $(backend_ids); do
    [ -f "backends/$id/headers.sh" ] || continue
    up=$(echo "$id" | tr a-z A-Z)
    for dir in target/headers/$id/*/; do
      tree=$(basename "$dir"); tu=$(echo "$tree" | tr a-z A-Z)
      eval "export AERIE_${up}_${tu}_HEADERS=$PWD/target/headers/$id/$tree"
    done
  done
}

leg_skips=0; test_skips=0
need() { [ "$2" -gt 0 ] || { echo "RED: $1 examined nothing"; return 1; }; }
# The harness prints `test <name> ... ` and its verdict in two writes, and with --nocapture a test's own line can land between them, so
# a summary or a skip line does not always start its line: both are counted wherever they stand.
passed() { grep -o 'test result: [a-zA-Z]*\. [0-9]* passed' "$out" | awk '{ p += $4 } END { print p + 0 }'; }

leg_fmt() {
  cargo fmt --all --check >"$out" 2>&1 || { head -5 "$out"; echo "RED: fmt differs"; return 1; }
  n=$(git ls-files | grep -c '\.rs$'); echo "examined: $n rust files"; need fmt "$n"
}

leg_clippy() {
  build_env || return 1
  cargo clippy --release -j "$JOBS" --workspace --all-targets -- -D warnings >"$out" 2>&1
  rc=$?
  grep -E "^(warning|error)" "$out" | sort | uniq -c | sort -rn | head -8
  n=$(git ls-files | grep -c '\.rs$'); echo "examined: clippy over $n rust files, warnings denied"
  [ $rc -eq 0 ] || { echo "RED: clippy"; return 1; }; need clippy "$n"
}

# Every test file must contribute tests: a file that contributes none is red. A test that
# checks nothing says so with one `skipped: <test>: <reason> [<variable>]` line (tests/common/mod.rs); the count is shown, and a skip on a
# variable that is set in this environment (stated but not honoured) is red.
leg_test() {
  build_env || return 1
  cargo test --release -j "$JOBS" --workspace --no-fail-fast -- --nocapture >"$out" 2>&1
  rc=$?; n=$(passed); grep -E "FAILED|panicked|^error" "$out" | head -5
  per_file=$(awk '/^ *Running tests\// { name = $2 } /^running [0-9]+ tests?$/ && name != "" { print name, $2; name = "" }' "$out")
  files=; empty=
  for f in replay/tests/*.rs; do
    count=$(echo "$per_file" | awk -v f="${f#replay/}" '$1 == f { c = $2 } END { print c + 0 }')
    files="$files $(basename "$f" .rs)=$count"
    [ "$count" -gt 0 ] || empty="$empty $f"
  done
  skips=$(grep -o 'skipped: ' "$out" | grep -c .); test_skips=$skips
  echo "examined: $n tests passed, $skips skipped; per file:$files"
  [ $rc -eq 0 ] || { echo "RED: cargo test"; return 1; }
  [ -z "$empty" ] || { echo "RED: test files that contribute no tests:$empty"; return 1; }
  for v in $(grep -o 'skipped: .*\[[A-Z_]*\]$' "$out" | sed -E 's/.*\[([A-Z_]*)\]$/\1/' | sort -u); do
    eval "state=\${$v+set}"
    [ "$state" != set ] || { echo "RED: a test was skipped on $v, which is set"; return 1; }
  done
  need test "$n"
}

# each built library exports its entry and, when it carries the runtime door, exactly the door functions of that runtime; no library
# needs an OpenMP runtime or exports the CUDA runtime (check_exports.sh prints one line per library, the cuda one naming the mode it
# checked: with or without the device runtime). The rules are tested on synthetic lists first.
leg_exports() {
  build_env || return 1
  sh ci/export_rules_test.sh >"$out" 2>&1 || { cat "$out"; echo "RED: ci/export_rules_test.sh"; return 1; }
  echo "examined: $(cat "$out")"
  sh check_exports.sh >"$out" 2>"$out.err" || { tail -3 "$out" "$out.err"; echo "RED: check_exports.sh"; return 1; }
  n=$(grep -c . "$out"); echo "examined: $n libraries: $(tr '\n' ';' < "$out")"
  want=$(backend_ids | grep -c .)
  [ "$n" -eq "$want" ] || { echo "RED: expected one symbol line for each of the $want libraries, got $n"; return 1; }
}

# refuses, by name, an eagle source root that lacks one of its entries (see "Eagle source root" in the header of this file)
door_root() {
  for entry in eagle/door/eg_door.h eagle/door/sources.txt plugin/dlpack.h; do
    [ -e "$AERIE_EAGLE_SRC/$entry" ] || {
      echo "RED: AERIE_EAGLE_SRC $AERIE_EAGLE_SRC lacks $entry; the \"Eagle source root\" lines in the header of ci/gate.sh say what it holds"
      return 1
    }
  done
}

# builds the binding for the interpreter $1 (its headers $2; empty: the interpreter's own) and runs binding/test_binding.py on it
# (the built binding first on PYTHONPATH, then the caller's own entries: an optional library a row asks for, such as Warp, comes from there)
build_and_test_binding() {
  door_root || return 1
  contract_libraries || return 1
  PYTHON=$1 PY_INCLUDE=$2 sh binding/build.sh >"$out" 2>&1; rc=$?
  tail -4 "$out"
  g=$(grep -c "GATE GREEN" "$out"); echo "examined: binding build for $1, GATE GREEN lines: $g"
  [ $rc -eq 0 ] || { echo "RED: binding build"; return 1; }; need binding "$g" || return 1
  JOBS=$JOBS sh ci/dist.sh >"$out" 2>&1 || { grep -E "^error" "$out" | head -3; echo "RED: library build (ci/dist.sh)"; return 1; }
  case $(uname -s) in Darwin) ext=dylib ;; *) ext=so ;; esac
  # the binding's tests open the library of the host kind and the one of the device kind, found by the entry their manifests state
  host=$(backend_library "$(backend_with_entry host)"); device=$(backend_library "$(backend_with_entry device)")
  (cd binding && PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" AERIE_DIST="$PWD/../dist" HOST_LIB="$PWD/../dist/$host/lib$host.$ext" CUDA_LIB="$PWD/../dist/$device/lib$device.$ext" ABI1_LIB="build/libabi1.$ext" \
    CONTRACT0_LIB="build/libcontract0.$ext" "$1" test_binding.py) >"$out" 2>&1 || { tail -5 "$out"; echo "RED: test_binding.py"; return 1; }
  line=$(grep -E "^test_binding: [0-9]+ checks passed" "$out"); echo "examined: $line"
  need binding "$(echo "$line" | tr -dc '0-9 ' | awk '{print $1 + 0}')"
}

# the binding's build and its gate, then its tests; it must print GATE GREEN
leg_binding() {
  build_env || return 1
  [ -n "$PYTHON" ] || { echo "RED: PYTHON is not set"; return 1; }
  build_and_test_binding "$PYTHON" ""
}

# the same for Python 3.12, the floor of the binding's stable ABI, with NumPy 2.2.5 or newer: older releases import every DLPack
# array read-only, and the rows that write into an imported array need it writable;
# skipped, with a line saying so, when no such interpreter exists
leg_floor() {
  build_env || return 1
  floor=${PYTHON_FLOOR:-$(command -v python3.12)}
  if [ -z "$floor" ] || [ ! -x "$floor" ]; then echo "skipped: no Python 3.12 interpreter (set PYTHON_FLOOR, and FLOOR_INCLUDE for its headers)"; leg_skips=$((leg_skips + 1)); return 0; fi
  "$floor" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "RED: $floor is not Python 3.12"; return 1; }
  "$floor" -c 'import numpy, sys; sys.exit(tuple(int(x) for x in numpy.__version__.split(".")[:3]) < (2, 2, 5))' \
    || { echo "RED: $floor has no NumPy 2.2.5 or newer, which the rows that write into an imported array need"; return 1; }
  build_and_test_binding "$floor" "${FLOOR_INCLUDE:-}"
}

# the abi number has one source: the header's define. The loader and the table test read it from there.
leg_abi() {
  build_env || return 1
  defs=$(git ls-files contract loader components backends replay binding | xargs grep -E '^[ \t]*#[ \t]*define[ \t]+OB_ABI[ \t]' 2>/dev/null | wc -l | tr -d ' ')
  echo "examined: $defs definition(s) of OB_ABI (contract/aerie.h is the one source)"
  [ "$defs" -eq 1 ] || { echo "RED: OB_ABI is defined $defs times"; return 1; }
  cargo test --release -j "$JOBS" -p aerie_replay --test table >"$out" 2>&1; rc=$?; n=$(passed)
  echo "examined: the table test, $n passed (header define equals the library's entry table abi)"
  [ $rc -eq 0 ] || { grep -E "FAILED|panicked|^error" "$out" | head -3; echo "RED: table test"; return 1; }; need abi "$n"
}

# the binding and the libraries are built, then the wheels are written from them and installed by name from the wheel folder into a fresh
# environment under a temporary folder (no network, no other package of ours); there, from outside the tree, the versions, the modules and the
# opened backends are checked. A second set of wheels one version newer is then installed over the first with plain pip: it must replace it.
# The newer set is built with AERIE_TEST_DEV_NUMBER, which only this leg sets; dist/ is rebuilt at the real version afterwards.
leg_wheels() {
  build_env || return 1
  [ -n "$PYTHON" ] || { echo "RED: PYTHON is not set"; return 1; }
  build_and_test_binding "$PYTHON" "" || return 1
  rm -rf dist/wheels dist/wheels_next
  "$PYTHON" ci/wheels.py build >"$out" 2>&1 || { tail -3 "$out"; echo "RED: ci/wheels.py build"; return 1; }
  cat "$out"; n=$(ls dist/wheels/*.whl | wc -l | tr -d ' '); need wheels "$n" || return 1
  want=$(($(backend_ids | grep -c .) + 1))
  [ "$n" -eq "$want" ] || { echo "RED: expected $want wheels (the binding and one per backend), got $n"; return 1; }
  version=$(sh ci/version.sh) || return 1
  # a newer build: one more commit after the tag, or the first one after a release
  case $version in *.dev*) dev=$((${version##*.dev} + 1)) ;; *) dev=1 ;; esac
  newer=$(AERIE_TEST_DEV_NUMBER=$dev sh ci/version.sh)
  scratch=$(mktemp -d "${TMPDIR:-/tmp}/wheels_venv.XXXXXX")
  "$PYTHON" -m venv "$scratch/venv" >"$out" 2>&1 || { tail -3 "$out"; echo "RED: venv"; return 1; }
  names=$("$PYTHON" ci/wheels.py names | tr '\n' ' ')
  wheels_dir=$PWD/dist/wheels; next_dir=$PWD/dist/wheels_next
  # shellcheck disable=SC2086
  "$scratch/venv/bin/python" -m pip install --quiet --no-index --find-links "$wheels_dir" $names >"$out" 2>&1 \
    || { tail -3 "$out"; echo "RED: pip install of the wheels"; return 1; }
  (cd "$scratch" && PYTHONPATH= "$scratch/venv/bin/python" -I "$OLDPWD/ci/wheels.py" check "$version" $names) >"$out" 2>&1 \
    || { tail -3 "$out"; echo "RED: wheels check"; return 1; }
  echo "examined: $(cat "$out")"
  AERIE_TEST_DEV_NUMBER=$dev JOBS=$JOBS sh ci/dist.sh >"$out" 2>&1 || { tail -3 "$out"; echo "RED: ci/dist.sh for the newer version"; return 1; }
  AERIE_TEST_DEV_NUMBER=$dev "$PYTHON" ci/wheels.py build "$next_dir" >"$out" 2>&1 || { tail -3 "$out"; echo "RED: newer wheels build"; return 1; }
  JOBS=$JOBS sh ci/dist.sh >"$out" 2>&1 || { tail -3 "$out"; echo "RED: ci/dist.sh back at the real version"; return 1; }
  # shellcheck disable=SC2086
  "$scratch/venv/bin/python" -m pip install --quiet --upgrade --no-index --find-links "$next_dir" $names >"$out" 2>&1 \
    || { tail -3 "$out"; echo "RED: pip install of the newer wheels"; return 1; }
  (cd "$scratch" && PYTHONPATH= "$scratch/venv/bin/python" -I "$OLDPWD/ci/wheels.py" check "$newer" $names) >"$out" 2>&1 \
    || { tail -3 "$out"; echo "RED: the newer wheels did not replace the older ones"; return 1; }
  echo "examined: $version replaced by $newer: $(cat "$out")"
  rm -rf "$scratch" dist/wheels_next
}

# Every backend folder is built into dist/ and checked against the one door contract (ci/conformance.sh): a failed check is RED, a check
# that needs the backend's own machine is printed as NOT RUN with its reason and is never counted as a pass.
leg_conformance() {
  build_env || return 1
  JOBS=$JOBS sh ci/dist.sh >"$out" 2>&1 || { tail -3 "$out"; echo "RED: ci/dist.sh"; return 1; }
  sh ci/conformance.sh >"$out" 2>&1; rc=$?
  cat "$out"
  n=$(grep -c ' passed, ' "$out"); want=$(backend_ids | grep -c .)
  [ "$n" -eq "$want" ] || { echo "RED: expected one summary line for each of the $want backends, got $n"; return 1; }
  return $rc
}

leg_ruff() {
  command -v ruff >/dev/null 2>&1 || { echo "RED: ruff is not on PATH"; return 1; }
  n=$(git ls-files | grep -c '\.py$'); echo "examined: $n python files"; need ruff "$n" || return 1
  ruff check >"$out" 2>&1 || { tail -5 "$out"; echo "RED: ruff check"; return 1; }
  ruff format --check >"$out" 2>&1 || { tail -5 "$out"; echo "RED: ruff format"; return 1; }
}

# The C files are formatted by clang-format major version $CFORMAT_MAJOR (the formatter's output differs between majors): on another
# major this leg skips, saying so.
CFORMAT_MAJOR=23
leg_cformat() {
  command -v clang-format >/dev/null 2>&1 || { echo "RED: clang-format is not on PATH"; return 1; }
  major=$(clang-format --version | sed -E 's/^.*version ([0-9]+)\..*$/\1/')
  if [ "$major" != "$CFORMAT_MAJOR" ]; then echo "skipped: clang-format $major found, the C files are pinned to $CFORMAT_MAJOR"; leg_skips=$((leg_skips + 1)); return 0; fi
  n=$(echo "$CFILES" | grep -c .); echo "examined: $n C files in loader/ contract/ binding/template/"; need cformat "$n" || return 1
  # shellcheck disable=SC2086
  clang-format --dry-run -Werror $CFILES >"$out" 2>&1 || { grep -E "error" "$out" | head -5; echo "RED: clang-format differs"; return 1; }
}

leg_tidy() {
  [ -n "$CLANG_TIDY" ] || { echo "RED: CLANG_TIDY is not set (examined: 0 files)"; return 1; }
  [ -n "$PYTHON" ] || { echo "RED: PYTHON is not set (the binding template includes Python.h)"; return 1; }
  door_root || return 1
  pyinc=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
  tfiles=$(git ls-files loader binding/template | grep '\.c$')
  n=$(echo "$tfiles" | grep -c .); echo "examined: $n C files of loader/ and binding/template/ with .clang-tidy"; need tidy "$n" || return 1
  # shellcheck disable=SC2086
  "$CLANG_TIDY" $tfiles -- -std=c11 -Icontract -Ibinding/template -I"$pyinc" -I"$AERIE_EAGLE_SRC" -I"$AERIE_EAGLE_SRC/eagle/door/test/c_shim" -I../raptor/rs/ir/include >"$out" 2>&1 \
    || { grep -E "error|warning" "$out" | head -5; echo "RED: clang-tidy"; return 1; }
}

# The base crates name no backend: no file of components/lowering, components/toolkit or components/manifest holds a word of
# ci/base_words.txt (the rule of matching and the one accepted token are stated in that file).
leg_words() {
  files=$(git ls-files components/lowering components/toolkit components/manifest | grep -E '\.(rs|json|toml|md)$')
  n=$(echo "$files" | grep -c .); echo "examined: $n files of the three base crates"; need words "$n" || return 1
  grep -vE '^(#|accept |[[:space:]]*$)' ci/base_words.txt >"$out.words"
  strip=$(sed -n 's/^accept \([^ ]*\) .*$/-e s\/\1\/\/g/p' ci/base_words.txt)
  : >"$out.hits"
  for f in $files; do
    # shellcheck disable=SC2086
    sed $strip "$f" | grep -n -i -E -f "$out.words" | sed "s|^|$f:|" >>"$out.hits"
  done
  hits=$(grep -c . "$out.hits")
  echo "examined: $(grep -c . "$out.words") words, $hits hits"
  [ "$hits" -eq 0 ] || { head -8 "$out.hits"; echo "RED: the base names a backend"; return 1; }
}

# No file of one backend names a path of another: a backend depends on components/, contract/ and the sibling repositories only.
# RED lists <file>:<line> of each hit. A path is `backends/<other>/` or `../<other>/` written in a file of a backend (the second
# form is how a crate or a script of the folder beside it would be reached).
leg_folders() {
  if [ -z "$FOLDERS_SELF_TEST" ]; then
    sh ci/folders_test.sh >"$out" 2>&1 || { cat "$out"; echo "RED: ci/folders_test.sh"; return 1; }
    echo "examined: $(cat "$out")"
  fi
  : >"$out.hits"
  examined=0
  for id in $(backend_ids); do
    others=$(backend_ids | grep -vx "$id" | paste -sd'|' -)
    files=$(git ls-files "backends/$id")
    examined=$((examined + $(echo "$files" | grep -c .)))
    [ -n "$others" ] || continue
    # shellcheck disable=SC2086
    grep -nE "(backends|\.\.)/($others)/" $files /dev/null | grep -v ':Binary' >>"$out.hits" || true
  done
  echo "examined: $examined files of $(backend_ids | grep -c .) backend folders, $(grep -c . "$out.hits") hits"
  need folders "$examined" || return 1
  [ ! -s "$out.hits" ] || { head -8 "$out.hits"; echo "RED: a backend names a path of another backend"; return 1; }
}

legs=${*:-fmt clippy test exports conformance binding floor abi wheels ruff cformat tidy words folders}
# a leg that skipped has proven nothing: it is listed as SKIPPED, never as green
green=; red=; skipped=
for l in $legs; do
  echo "== $l"
  before=$leg_skips
  if "leg_$l"; then
    if [ "$leg_skips" -gt "$before" ]; then skipped="$skipped $l"; else green="$green $l"; fi
  else red="$red $l"; fi
done
echo "skipped in total: $test_skips test(s), $leg_skips leg(s) (python3.12 / clang-format)"
echo "GREEN:$green"; [ -z "$skipped" ] || echo "SKIPPED:$skipped"; [ -z "$red" ] || echo "RED:$red"
[ -z "$red" ]
