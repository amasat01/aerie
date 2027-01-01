#!/bin/sh
# The binding under ThreadSanitizer: builds it with AERIE_SANITIZE=thread for PYTHON, runs binding/test_free_threaded.py (its rows
# and the lock-order rows of test_door_threads.py) on the cpu library HOST_LIB names, then builds the binding again without the
# sanitizer, so binding/build is left as build.sh leaves it. The threaded rows are the rows that print a
# `THREADED <group> <row> <threads>` line, read from the test's source (each `threaded("<group>", "<row>"` call and each literal
# THREADED line). Exits non-zero on any sanitizer report, on a failed test and on a threaded row that did not run; its last line
# names the two groups apart: how many rows of each ran with how many threads, and, on an interpreter with the interpreter lock,
# the group `sections` NOT RUN by name (its rows run as values rows, but their claim, the critical sections, needs a free-threaded
# interpreter).
#
#   PYTHON=<interpreter> HOST_LIB=<cpu library> AERIE_EAGLE_SRC=<eagle root> sh ci/binding_tsan.sh
#
# The group `counts` (the binding's atomic counts and the spans it runs without the interpreter lock) runs in parallel on any
# interpreter, so its proof holds under the lock too. The group `sections` is proven only on a free-threaded interpreter. On Linux
# PYTHON must be an interpreter built with ThreadSanitizer (the runtime lives in the executable). On macOS the runtime of the
# compiler build.sh uses is inserted into PYTHON. OUT: the folder of the log (default: binding/build).
repo=$(cd "$(dirname "$0")/.." && pwd) || exit 2
binding=$repo/binding
out=${OUT:-$binding/build}
: "${PYTHON:?set PYTHON to the interpreter the binding is built for}"
test -f "${HOST_LIB:?set HOST_LIB to the cpu library}" || { echo "HOST_LIB: no file $HOST_LIB"; exit 2; }
log=$out/binding_tsan.log
mkdir -p "$out" || exit 2
AERIE_SANITIZE=thread sh "$binding/build.sh" > "$out/binding_tsan_build.log" 2>&1 ||
  { tail -5 "$out/binding_tsan_build.log"; echo "FAIL  the sanitized build"; exit 1; }
# On macOS the runtime is inserted at the interpreter's start, exported by this shell (the system drops it on the way through a
# protected binary such as env), and kept there (strip_env=0) for the interpreters a test starts. A framework build's python is a
# stub that starts the interpreter of its Python.app: that interpreter is started directly, and told the environment PYTHON
# belongs to (a virtual environment's packages) through __PYVENV_LAUNCHER__, as the stub tells it.
interpreter=$PYTHON
if [ "$(uname -s)" = Darwin ]; then
  interpreter=$("$PYTHON" -c 'import os, sys, sysconfig
prefix, version = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX"), sysconfig.get_config_var("VERSION")
app = os.path.join(prefix or "", "Python.framework", "Versions", version, "Resources/Python.app/Contents/MacOS/Python")
print(app if prefix and os.path.exists(app) else sys.executable)') || exit 2
fi
(
  cd "$binding" || exit 2
  if [ "$(uname -s)" = Darwin ]; then
    DYLD_INSERT_LIBRARIES=$(clang -print-file-name=libclang_rt.tsan_osx_dynamic.dylib)
    __PYVENV_LAUNCHER__=$PYTHON
    export DYLD_INSERT_LIBRARIES __PYVENV_LAUNCHER__
  fi
  TSAN_OPTIONS="halt_on_error=0 second_deadlock_stack=1 strip_env=0" PYTHONPATH="build" HOST_LIB="$HOST_LIB" "$interpreter" test_free_threaded.py
) > "$log" 2>&1
status=$?
# back to the build without the sanitizer, whatever the run gave
sh "$binding/build.sh" > "$out/binding_rebuild.log" 2>&1 || { tail -5 "$out/binding_rebuild.log"; echo "FAIL  the rebuild without the sanitizer"; exit 1; }

sed -n -e 's/.*threaded("\([a-z]*\)", "\([a-z_]*\)".*/\1 \2/p' -e 's/.*"THREADED \([a-z]*\) \([a-z_]*\) .*/\1 \2/p' \
  "$binding/test_free_threaded.py" | sort -u > "$out/tsan_rows_expected"
sed -n 's/^THREADED \([a-z]*\) \([a-z_]*\) .*/\1 \2/p' "$log" | sort -u > "$out/tsan_rows_ran"
missing=$(grep -vxFf "$out/tsan_rows_ran" "$out/tsan_rows_expected")
# group $1: "<ran> of <expected> rows ran (<threads> threads)"
group_line() {
  ran=$(grep -c "^$1 " "$out/tsan_rows_ran")
  expected=$(grep -c "^$1 " "$out/tsan_rows_expected")
  threads=$(sed -n "s/^THREADED $1 [a-z_]* \([0-9]*\)\$/\1/p" "$log" | awk '{ n += $1 } END { print n + 0 }')
  echo "$ran of $expected rows ran ($threads threads)"
}
sections="sections: $(group_line sections)"
if [ "$("$PYTHON" -c 'import sys; print(int(getattr(sys, "_is_gil_enabled", lambda: True)()))')" = 1 ]; then
  sections="sections: NOT RUN, this interpreter has the interpreter lock ($(grep '^sections ' "$out/tsan_rows_expected" | cut -d' ' -f2 | tr '\n' ' ')ran as values rows only)"
fi
reports=$(grep -c '^WARNING: ThreadSanitizer' "$log")
grep -A30 '^WARNING: ThreadSanitizer' "$log" | head -60
[ "$status" = 0 ] || tail -5 "$log"
[ -z "$missing" ] || echo "threaded rows that did not run: $(echo $missing)"
summary="counts: $(group_line counts); $sections; $reports sanitizer report(s), test exit $status"
if [ "$status" = 0 ] && [ "$reports" = 0 ] && [ -z "$missing" ]; then
  echo "PASS  $summary"
else
  echo "FAIL  $summary; the whole output: $log"
  exit 1
fi
