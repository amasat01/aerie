#!/bin/sh
# The binding's own tests against INSTALLED wheels: the wheels are installed into a fresh environment from the folder alone, checked
# there (ci/wheels.py check), and binding/test_binding.py runs with the installed module and the installed libraries.
# Usage: sh ci/installed_test.sh <python> <wheel folder> <fixture folder> <version> <project>...
#   <fixture folder>  the test libraries (the abi1 backend folder and the door fixtures) the gate's binding build wrote into binding/build:
#                     they are inputs of the tests, never part of a wheel, and the one thing taken from the build
# Environment: AERIE_AETHER_SRC and AERIE_EAGLE_SRC (the checkouts at the tags of ci/siblings.lock: the tests read the door header and
# the aether headers), CXX (the host compiler the cpu library calls to build kernels).
# The build tree holds no module: the tests import the installed one, and the script stops if a built one is found beside them.
set -eu
cd "$(dirname "$0")/.."
[ $# -ge 5 ] || { echo "usage: sh ci/installed_test.sh <python> <wheel folder> <fixture folder> <version> <project>..." >&2; exit 2; }
python=$1 wheels=$(cd "$2" && pwd) fixtures=$(cd "$3" && pwd) version=$4
shift 4
case $(uname -s) in Darwin) ext=dylib ;; *) ext=so ;; esac
ls binding/build/_aerie* >/dev/null 2>&1 && { echo "RED: binding/build holds a built module; the test must use the installed one" >&2; exit 1; }
scratch=$(mktemp -d "${TMPDIR:-/tmp}/installed_test.XXXXXX")
trap 'rm -rf "$scratch"' EXIT

"$python" -m venv "$scratch/venv"
venv=$scratch/venv/bin/python
# NumPy 2.2.5 is the oldest that imports DLPack arrays writable, which the binding's tests need; it comes from the index, the wheels do not
"$venv" -m pip install --quiet --prefer-binary "numpy>=2.2.5"
"$venv" -m pip install --quiet --no-index --find-links "$wheels" "$@"
(cd "$scratch" && PYTHONPATH= "$venv" -I "$OLDPWD/ci/wheels.py" check "$version" "$@")

# the installed libraries by the names the tests know: dist/aerie_cpu and dist/aerie_cuda
mkdir "$scratch/dist"
"$venv" - "$scratch/dist" <<'PY'
import importlib.metadata
import os
import sys

for point in importlib.metadata.entry_points(group="hawk.backends"):
    os.symlink(point.dist.locate_file(point.value), os.path.join(sys.argv[1], point.value))
PY
mkdir -p binding/build
cp "$fixtures"/lib* binding/build/
cp -R "$fixtures"/abi1 binding/build/
# Where a platform has no cuda wheel (macOS) its folder is absent: the tests list the cuda rows as not applying (binding/test_end_to_end.py
# states which platforms may lack it) and run every other row; a missing cpu or embedded-c folder fails.
export AERIE_DIST="$scratch/dist"
if [ -d "$scratch/dist/aerie_cuda" ]; then
  export CUDA_LIB="$scratch/dist/aerie_cuda/libaerie_cuda.$ext"
fi
(cd binding && PYTHONPATH= HOST_LIB="$scratch/dist/aerie_cpu/libaerie_cpu.$ext" ABI1_LIB="build/abi1/libaerie_abi1.$ext" \
  "$venv" test_binding.py) >"$scratch/out" 2>&1 \
  || { tail -20 "$scratch/out"; echo "RED: test_binding.py against the installed wheels"; exit 1; }
grep -E "^not run: |^test_binding: " "$scratch/out"
grep -Eq "^test_binding: [0-9]+ checks passed" "$scratch/out" || { tail -5 "$scratch/out"; echo "RED: no pass line"; exit 1; }
