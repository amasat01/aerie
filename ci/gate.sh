#!/bin/sh
# The gate of the AERIE libraries (components/lowering and every folder of backends/) and the tools that prove them. Usage: sh ci/gate.sh [leg ...]   (no argument: every leg, in this order)
#   fmt clippy test exports conformance binding binding_tsan floor abi wheels ruff cformat tidy words folders docs isolation
# Environment: PYTHON (the interpreter the binding is built for; the binding leg is red without it), AERIE_EAGLE_SRC (the eagle source root; every leg that builds is red without it), CXX (the C++ compiler of the cpu library's runtime), CLANG_TIDY (the clang-tidy
# program; the tidy leg is RED without it), the cformat leg skips, saying so, unless clang-format is major version 23, PYTHON_FLOOR and FLOOR_INCLUDE (a Python 3.12 interpreter with NumPy and its headers; the floor leg
# skips, saying so, when the interpreter is absent; the default is the macOS command line tools' one). The siblings ../raptor and ../aether are inputs (RAPTOR names the first);
# every leg that builds first builds the contract's static libraries in it (raptor_ir, raptor_wings, raptor_support; a no-op when current), so no prior build is needed.
# Eagle source root (AERIE_EAGLE_SRC), the one input of the runtime: a checkout of eagle that holds eagle/door/ (the door's header, its source
# list sources.txt and its sources) and plugin/ (the DLPack header). The list names each source with its group and each group with its flags; the cpu library is built from the groups core, host and absent, the cuda library from core, host and device, the binding is compiled against its header,
# and the libraries embed the headers it holds. The binding and tidy legs refuse by name a root that lacks one of eagle/door/eg_door.h, eagle/door/sources.txt
# and plugin/dlpack.h. The build also needs CXX (a C++23 compiler; the cpu library links no threading runtime: the exports leg refuses one)
# and the raptor sibling (RAPTOR);
# no prebuilt door library is an input. The cuda library also embeds the door's device group when the machine has a CUDA toolkit (nvcc: HAWK_NVCC or PATH; see the header of
# backends/cuda/build.rs); without one it is built without the door, and the exports leg prints which mode it checked.
# The binding_tsan leg builds the binding and the cpu library's C and C++ objects with ThreadSanitizer (AERIE_SANITIZE=thread; see
# ci/binding_tsan.sh); the Rust code stays uninstrumented.
# Each leg prints what it examined and is RED when it examined nothing. The exit status is non-zero when any leg is red.
cd "$(dirname "$0")/.." || exit 2
. ./ci/backends.sh
JOBS=${JOBS:-2}
out=$(mktemp "${TMPDIR:-/tmp}/gate.XXXXXX")
trap 'rm -f "$out" "$out".*' EXIT
CFILES=$(git ls-files loader contract binding/template | grep -E '\.(c|h)$')

# A library that embeds headers prunes them itself, in its build script, from the checkouts that sit beside the repository
# (toolkit::prune); the one thing it needs from outside is the raptor IR and wings archives, which `contract_libraries` builds.
# builds the contract's static libraries in the raptor sibling (a no-op when current): the library builds stage them and the binding links them
contract_libraries() {
  cargo build --release -j "$JOBS" --manifest-path "${RAPTOR:-../raptor}/Cargo.toml" -p raptor_ir -p raptor_wings -p raptor_support >"$out" 2>&1 \
    || { grep -E "^error" "$out" | head -3; echo "RED: build of the contract libraries in ${RAPTOR:-../raptor}"; return 1; }
}

build_env() {
  [ -z "$contract_libraries_built" ] || return 0
  contract_libraries || return 1
  contract_libraries_built=1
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

# The workspace's lints (Cargo.toml: clippy's default and pedantic groups, missing docs, no unwrap or expect outside tests) are warnings, and
# this leg counts every finding per package and lint and holds it to ci/lint_ratchet.txt (ci/lint_count.py): a finding beyond the file is red,
# a clean package has no line, and a count below its line is red too, so the file only shrinks.
leg_clippy() {
  build_env || return 1
  command -v python3 >/dev/null 2>&1 || { echo "RED: python3 is not on PATH (ci/lint_count.py reads the clippy output)"; return 1; }
  cargo clippy --release -j "$JOBS" --workspace --all-targets --no-deps --keep-going --message-format=json >"$out" 2>"$out.err"
  rc=$?
  python3 ci/lint_count.py ci/lint_ratchet.txt <"$out" >"$out.lint"; lint_rc=$?
  cat "$out.lint"
  [ $rc -eq 0 ] || { grep -E "^error" "$out.err" | head -3; echo "RED: clippy did not finish"; return 1; }
  [ $lint_rc -eq 0 ] || { echo "RED: clippy findings differ from ci/lint_ratchet.txt"; return 1; }
  n=$(git ls-files | grep -c '\.rs$'); need clippy "$n"
}

# Every test file of every crate (<crate>/tests/<file>.rs) must contribute tests: a file that contributes none is red, and the count of a
# file is read from the listing of its own crate, so a file of one crate is never satisfied by a file of another that has the same name.
# A test that checks nothing says so with one `skipped: <test>: <reason> [<variable>]` line (tests/common/mod.rs): the leg lists each
# skipped test and is SKIPPED, not green, when there is one; a skip on a variable that is set in this environment (stated but not
# honoured) is red.
leg_test() {
  build_env || return 1
  cargo test --release -j "$JOBS" --workspace --no-fail-fast -- --nocapture >"$out" 2>&1
  rc=$?; n=$(passed)
  # the tests that failed, whatever panics other tests state on purpose: their count and the first one's name
  failed=$(grep -cE '^test .* \.\.\. FAILED$' "$out")
  [ "$failed" -eq 0 ] || echo "FAILED: $failed test(s), the first is $(grep -E '^test .* \.\.\. FAILED$' "$out" | head -1 | sed -E 's/^test (.*) \.\.\. FAILED$/\1/')"
  grep -E "^error" "$out" | head -3
  files=; empty=
  for dir in $(git ls-files | grep -E '/tests/[^/]+\.rs$' | sed 's|/tests/[^/]*$||' | sort -u); do
    pkg=$(sed -n 's/^name = "\(.*\)"$/\1/p' "$dir/Cargo.toml" | head -1)
    cargo test --release -j "$JOBS" -p "$pkg" --tests -- --list >"$out.list" 2>&1
    for f in $(git ls-files "$dir/tests" | grep -E '/tests/[^/]+\.rs$'); do
      count=$(awk -v f="tests/$(basename "$f")" '$1 == "Running" { on = ($2 == f); next } on && /: test$/ { c++ } END { print c + 0 }' "$out.list")
      files="$files $pkg/$(basename "$f" .rs)=$count"
      [ "$count" -gt 0 ] || empty="$empty $f"
    done
  done
  skips=$(grep -o 'skipped: ' "$out" | grep -c .); test_skips=$skips
  echo "examined: $n tests passed, $skips skipped; per file:$files"
  [ $rc -eq 0 ] || { echo "RED: cargo test"; return 1; }
  [ -z "$empty" ] || { echo "RED: test files that contribute no tests:$empty"; return 1; }
  for v in $(grep -o 'skipped: .*\[[A-Z_]*\]$' "$out" | sed -E 's/.*\[([A-Z_]*)\]$/\1/' | sort -u); do
    eval "state=\${$v+set}"
    [ "$state" != set ] || { echo "RED: a test was skipped on $v, which is set"; return 1; }
  done
  need test "$n" || return 1
  [ "$skips" -eq 0 ] || { grep -o 'skipped: .*' "$out" | sort | uniq -c | head -12; echo "$skips tests skipped"; leg_skips=$((leg_skips + 1)); }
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

# The checks test_binding.py passes in a full run without a device (532 in the run that set it); a run below it did not run a group of rows.
BINDING_ROWS_FLOOR=500
binding_not_run=0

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
  (cd binding && PYTHONPATH="build${PYTHONPATH:+:$PYTHONPATH}" AERIE_DIST="$PWD/../dist" HOST_LIB="$PWD/../dist/$host/lib$host.$ext" CUDA_LIB="$PWD/../dist/$device/lib$device.$ext" ABI1_LIB="build/abi1/libaerie_abi1.$ext" \
    "$1" test_binding.py) >"$out" 2>&1 || { tail -5 "$out"; echo "RED: test_binding.py"; return 1; }
  line=$(grep -E "^test_binding: [0-9]+ checks passed" "$out"); echo "examined: $line"
  checks=$(echo "$line" | tr -dc '0-9 ' | awk '{print $1 + 0}')
  need binding "$checks" || return 1
  # a run that skipped a group of rows (a missing module) lands far below the floor; rows that need a device or a library of the machine are
  # printed `not run: <why>` and make the leg SKIPPED, never green
  [ "$checks" -ge "$BINDING_ROWS_FLOOR" ] || { grep -E "^(not run|skipped):" "$out" | head -5; echo "RED: $checks checks passed, fewer than the floor of $BINDING_ROWS_FLOOR: a group of rows did not run"; return 1; }
  notrun=$(grep -c '^not run: ' "$out")
  [ "$notrun" -eq 0 ] || { grep '^not run: ' "$out" | head -8; echo "$notrun rows not run"; }
  binding_not_run=$notrun
}

# the binding's build and its gate, then its tests; it must print GATE GREEN
leg_binding() {
  build_env || return 1
  [ -n "$PYTHON" ] || { echo "RED: PYTHON is not set"; return 1; }
  build_and_test_binding "$PYTHON" "" || return 1
  [ "$binding_not_run" -eq 0 ] || leg_skips=$((leg_skips + 1))
}

# the binding built with ThreadSanitizer runs its threaded rows on the library of the host kind (ci/binding_tsan.sh); a report, a failed
# row or a threaded row that did not run is RED. The group `counts` is proven on any interpreter; the group `sections` only on a
# free-threaded one, and is a skip, NOT RUN by name, on an interpreter with the interpreter lock.
leg_binding_tsan() {
  build_env || return 1
  [ -n "$PYTHON" ] || { echo "RED: PYTHON is not set"; return 1; }
  door_root || return 1
  contract_libraries || return 1
  JOBS=$JOBS sh ci/dist.sh >"$out" 2>&1 || { grep -E "^error" "$out" | head -3; echo "RED: library build (ci/dist.sh)"; return 1; }
  case $(uname -s) in Darwin) ext=dylib ;; *) ext=so ;; esac
  host=$(backend_library "$(backend_with_entry host)")
  HOST_LIB="$PWD/dist/$host/lib$host.$ext" sh ci/binding_tsan.sh >"$out" 2>&1; rc=$?
  line=$(tail -1 "$out"); echo "examined: $line"
  rows=$(echo "$line" | sed -n 's/^[A-Z]*  counts: \([0-9]*\) of .*/\1/p')
  need binding_tsan "${rows:-0}" || return 1
  [ $rc -eq 0 ] || { tail -12 "$out"; echo "RED: binding_tsan"; return 1; }
  case $line in *"sections: NOT RUN"*) leg_skips=$((leg_skips + 1)) ;; esac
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
  build_and_test_binding "$floor" "${FLOOR_INCLUDE:-}" || return 1
  [ "$binding_not_run" -eq 0 ] || leg_skips=$((leg_skips + 1))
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
  # the binding states its release (RELEASE): the newer set's binding is built at the newer version, then back at the real one
  AERIE_TEST_DEV_NUMBER=$dev JOBS=$JOBS sh ci/dist.sh >"$out" 2>&1 || { tail -3 "$out"; echo "RED: ci/dist.sh for the newer version"; return 1; }
  AERIE_TEST_DEV_NUMBER=$dev PYTHON=$PYTHON sh binding/build.sh >"$out" 2>&1 || { tail -3 "$out"; echo "RED: binding build for the newer version"; return 1; }
  AERIE_TEST_DEV_NUMBER=$dev "$PYTHON" ci/wheels.py build "$next_dir" >"$out" 2>&1 || { tail -3 "$out"; echo "RED: newer wheels build"; return 1; }
  JOBS=$JOBS sh ci/dist.sh >"$out" 2>&1 || { tail -3 "$out"; echo "RED: ci/dist.sh back at the real version"; return 1; }
  PYTHON=$PYTHON sh binding/build.sh >"$out" 2>&1 || { tail -3 "$out"; echo "RED: binding build back at the real version"; return 1; }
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
  # AERIE_RELEASE: build.sh defines the release the module states
  "$CLANG_TIDY" $tfiles -- -std=c11 -DAERIE_RELEASE="\"$(sh ci/version.sh)\"" -Icontract -Ibinding/template -I"$pyinc" -I"$AERIE_EAGLE_SRC" -I../raptor/rs/ir/include >"$out" 2>&1 \
    || { grep -E "error|warning" "$out" | head -5; echo "RED: clang-tidy"; return 1; }
}

# The base crates name no backend: no file of components/lowering, components/toolkit, components/manifest or components/record holds a word of
# ci/base_words.txt (the rule of matching and the accepted tokens are stated in that file). It checks backend, tool, image and architecture
# words only: `host` and `device` are the two target kinds the base crates are written for and are not checked.
leg_words() {
  files=$(git ls-files components/lowering components/toolkit components/manifest components/record | grep -E '\.(rs|json|toml|md)$')
  n=$(echo "$files" | grep -c .); echo "examined: $n files of the four base crates"; need words "$n" || return 1
  grep -vE '^(#|accept |[[:space:]]*$)' ci/base_words.txt >"$out.words"
  strip=$(sed -n 's/^accept \([^ ]*\) .*$/-e s\/\1\/\/g/p' ci/base_words.txt)
  : >"$out.hits"
  for f in $files; do
    # shellcheck disable=SC2086
    sed $strip "$f" | grep -n -i -E -f "$out.words" | sed "s|^|$f:|" >>"$out.hits"
  done
  hits=$(grep -c . "$out.hits")
  echo "examined: $(grep -c . "$out.words") words, $hits hits; $(grep -c '^accept ' ci/base_words.txt) accepted tokens; not checked: host and device, the two target kinds the base is written for"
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

# The isolation proof of every backend (ci/isolation.sh, which states what each leg measures): the read set of each library's
# build within its stated inputs and every declared crate named, an edit outside moving nothing and one inside moving it, and the
# same folder rebuilding the same bytes. It runs over copies under ISOLATION_ROOT (default target/isolation, kept, so a later run
# rebuilds only what changed). The merge across separately built libraries is replay/tests/wing_split_merge.rs, in the test leg.
leg_isolation() {
  # shellcheck disable=SC2046
  ISOLATION_ROOT=${ISOLATION_ROOT:-$PWD/target/isolation} sh ci/isolation.sh $(backend_ids) >"$out" 2>&1
  status=$?
  grep -E '^(== |built:|read set|edges:|outside:|inside:|same folder|RED|GREEN)' "$out" | cut -c1-220
  return $status
}

# The documentation builds from nothing with every warning an error: DOCS_PYTHON is an interpreter that has the packages of
# docs/requirements.txt, and SITE_SRC is a checkout of the landing site, which holds the shared docs skin (module raptor_docs).
# The leg is RED when either is unset. Pages are prose only: no sibling repository and no compiler is needed.
leg_docs() {
  [ -n "$DOCS_PYTHON" ] && [ -n "$SITE_SRC" ] || { echo "RED: set DOCS_PYTHON (an interpreter with docs/requirements.txt installed) and SITE_SRC (a checkout of the landing site); examined: 0 pages"; return 1; }
  built=$(mktemp -d "${TMPDIR:-/tmp}/aerie_docs.XXXXXX")
  (cd docs && PYTHONPATH="$SITE_SRC" "$DOCS_PYTHON" -m sphinx -q -W --keep-going -E -b html -j 1 . "$built") >"$out" 2>&1 \
    || { tail -8 "$out"; rm -rf "$built"; echo "RED: the strict documentation build"; return 1; }
  n=$(find "$built" -name '*.html' | wc -l | tr -d ' ')
  rm -rf "$built"
  echo "examined: $n html pages built with warnings as errors"; need docs "$n"
}

legs=${*:-fmt clippy test exports conformance binding binding_tsan floor abi wheels ruff cformat tidy words folders docs isolation}
# a leg that skipped has proven nothing: it is listed as SKIPPED, never as green
green=; red=; skipped=
for l in $legs; do
  echo "== $l"
  before=$leg_skips
  if "leg_$l"; then
    if [ "$leg_skips" -gt "$before" ]; then skipped="$skipped $l"; else green="$green $l"; fi
  else red="$red $l"; fi
done
echo "skipped in total: $test_skips test(s), $leg_skips leg(s) (python3.12 / clang-format / not run rows)"
echo "GREEN:$green"; [ -z "$skipped" ] || echo "SKIPPED:$skipped"; [ -z "$red" ] || echo "RED:$red"
[ -z "$red" ]
