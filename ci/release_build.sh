#!/bin/sh
# Builds, gates and repairs the wheels of one platform for a release.
# Usage: sh ci/release_build.sh <out folder> base|cuda <python>...
#   base   every project but the cuda one; the binding once per interpreter (the first is the regular one, whose wheel is the
#          stable-ABI wheel; each later one is a free-threaded build and gets a wheel of its own tag)
#   cuda   the cuda wheel alone, built with the toolkit ci/cuda_redist.sh pins;
#          only the first interpreter is used, since the binding wheel is not part of this build
# Each interpreter runs the gate legs `conformance` (first one only) and `wheels`: the libraries are built, checked against the door
# contract, written into wheels and the wheels installed into a scratch environment and checked there. The wheels are then made
# portable: auditwheel on Linux (it tags manylinux_2_28 and refuses a library that needs a newer glibc or a library of the machine),
# delocate on macOS (it refuses a library outside the system's and the wheel's own). A wheel that gains a bundled library fails
# the installed check later by name: a backend wheel holds one folder and nothing else.
# Environment: AERIE_AETHER_SRC and AERIE_EAGLE_SRC (the checkouts at the tags of ci/siblings.lock), the raptor checkout beside this
# one, CXX and NM (ci/manylinux_toolchain.sh on Linux), CUDA_CACHE (the download cache of the toolkit archives) in the cuda mode.
set -eu
cd "$(dirname "$0")/.."
[ $# -ge 3 ] || { echo "usage: sh ci/release_build.sh <out folder> base|cuda <python>..." >&2; exit 2; }
out=$1 mode=$2
shift 2
case $mode in base | cuda) ;; *) echo "ci/release_build.sh: mode is base or cuda, not '$mode'" >&2; exit 2 ;; esac
mkdir -p "$out"
out=$(cd "$out" && pwd)
stage=$(mktemp -d "${TMPDIR:-/tmp}/release_stage.XXXXXX")

if [ "$mode" = cuda ]; then
  : "${CUDA_CACHE:?the download cache}"
  sh ci/cuda_redist.sh fetch "$(uname -m)" /opt/cuda "$CUDA_CACHE"
  export HAWK_NVCC=/opt/cuda/bin/nvcc
  set -- "$1"
fi
cuda_stem=raptor_backend_cuda

legs="conformance wheels"
for python in "$@"; do
  PYTHON=$python JOBS=${JOBS:-4} sh ci/gate.sh $legs
  legs=wheels
  for wheel in dist/wheels/*.whl; do
    case $(basename "$wheel") in "$cuda_stem"-*) cuda=cuda ;; *) cuda=base ;; esac
    # the backend wheels of the first interpreter are kept: they are the same for every interpreter
    [ "$cuda" = "$mode" ] && [ ! -e "$stage/$(basename "$wheel")" ] && cp "$wheel" "$stage/"
  done
done
[ -n "$(ls "$stage")" ] || { echo "ci/release_build.sh: the gate left no $mode wheel" >&2; exit 1; }

for wheel in "$stage"/*.whl; do
  case $(uname -s) in
    Linux) auditwheel repair --plat "manylinux_2_28_$(uname -m)" -w "$out" "$wheel" ;;
    Darwin) delocate-wheel --require-archs arm64 -w "$out" "$wheel" ;;
    *) echo "ci/release_build.sh: no wheel repair for $(uname -s)" >&2; exit 1 ;;
  esac
done
ls -l "$out"
