#!/bin/sh
# generated C + template + loader + libraptor_ir.a -> build/<module file> ; then the gate. The file is _aerie.abi3.so, or the
# interpreter's own extension name when it is free-threaded (ci/wheels.py extension names it; template/module.h picks the API).
# Needs PYTHON (an interpreter whose headers the extension is built against; PY_INCLUDE names another header directory, e.g. of an
# interpreter whose sysconfig points nowhere) and cargo on PATH. A regular interpreter gets the stable-ABI module (Python 3.12 and later); a free-threaded one gets the same sources built against its own API.
# AERIE_SANITIZE=thread builds the module with ThreadSanitizer (the race gate of hawk loads it into a ThreadSanitizer interpreter; the
# libraries of ci/dist.sh read the same variable); any other value is refused. The Rust static library stays uninstrumented.
# RAPTOR is the raptor checkout (default: the sibling folder of this repository); RX_LIB and RX_INC override its library and header.
set -e
here=$(cd "$(dirname "$0")" && pwd)
case ${AERIE_SANITIZE:-} in
  '') san= ;;
  thread) san="-fsanitize=thread -g" ;;
  *) echo "build.sh: AERIE_SANITIZE is ${AERIE_SANITIZE}: the one sanitizer built in is thread" >&2; exit 1 ;;
esac
repo=$(cd "$here/.." && pwd)
: "${PYTHON:?set PYTHON to the interpreter the extension is built for}"
# AERIE_EAGLE_SRC is the eagle source root, the one input of the runtime: door.c is compiled against its door header
# (eagle/door/eg_door.h) and the DLPack header it vendors (plugin/dlpack.h), and the fixtures' sources are its door's own.
: "${AERIE_EAGLE_SRC:?set AERIE_EAGLE_SRC to the eagle source root}"
eagle=$AERIE_EAGLE_SRC
raptor=${RAPTOR:-$repo/../raptor}
lib=${RX_LIB:-$raptor/target/release/libraptor_wings.a}
inc=${RX_INC:-$raptor/rs/ir/include}
wings_inc=${RW_INC:-$raptor/rs/wings/include}
# the front end's surface: what it builds, what it reads back, and the analyses it asks (the query header holds the kind test, walks and constants)
hdrs="--header $inc/raptor_ir.h --header $inc/raptor_ir_front.h --header $inc/raptor_ir_query.h --header $wings_inc/raptor_wings_front.h"
py=${PY_INCLUDE:-$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')}
mkdir -p "$here/build"
# Runs a cargo build, shows its last line, and stops the script with the whole output when it fails: a pipe into tail would hide the
# status and the script would go on to link whatever library an earlier build left. Cargo itself rebuilds exactly what is older than
# its sources, so every library this script links is asked for on every run.
# Its first argument is the file that takes cargo's standard output (the messages a later step reads), or `-` for none.
cargo_build() {
  messages=$1
  shift
  [ "$messages" != - ] || messages=$here/build/cargo.out
  if ! cargo build -j 2 --release "$@" > "$messages" 2> "$here/build/cargo.log"; then
    cat "$here/build/cargo.log" >&2
    echo "build.sh: cargo build $* failed" >&2
    exit 1
  fi
  tail -1 "$here/build/cargo.log"
}
# the static library of the raptor checkout, unless a caller names its own
[ -n "${RX_LIB:-}" ] || cargo_build - --manifest-path "$raptor/Cargo.toml" -p raptor_wings
cargo_build - --manifest-path "$here/gen/Cargo.toml"
gen=$repo/target/release/gen
# the manifest checks the loader answers three calls with (components/manifest)
cargo_build - --manifest-path "$repo/Cargo.toml" -p aerie_manifest
manifest_lib=$repo/target/release/libaerie_manifest.a
module=$here/build/$("$PYTHON" "$repo/ci/wheels.py" extension)
mkdir -p "$here/build"
"$gen" $hdrs --header "$repo/contract/aerie.h" --door-header "$eagle/eagle/door/eg_door.h" --generated "$here/build/_aerie.c"
# check 8: the door header's layouts against its door number; writes the assertions compiled below and compares the Rust types
"$gen" --layout --door "$repo/contract/aerie.h" --layouts "$here/gen/abi_layouts.txt" --header-check "$here/build/header_check.c" \
  --rust "$repo/components/record/src/abi/aerie_h.rs"
for std in c11 c17; do
  clang -x c -std=$std -Wall -Wextra -Werror -pedantic -I"$repo/contract" -I"$inc" -c "$here/build/header_check.c" -o "$here/build/header_check_$std.o"
done
for std in c++17 c++20; do
  clang++ -std=$std -Wall -Wextra -Werror -pedantic -I"$repo/contract" -I"$inc" -I"$here/build" -c "$here/header_check.cpp" -o "$here/build/header_check_$std.o"
done
# the release this binding is built as (the module constant RELEASE)
release=$(sh "$repo/ci/version.sh")
for f in "$here/build/_aerie.c" "$here/template/types.c" "$here/template/door.c" "$repo/loader/loader.c"; do
  # shellcheck disable=SC2086
  clang $san -std=c11 -O2 -fPIC -Wall -Wextra -Werror -DAERIE_RELEASE="\"$release\"" -I"$here/template" -I"$inc" -I"$wings_inc" -I"$repo/contract" -I"$eagle" -I"$py" -c "$f" -o "$here/build/$(basename "$f" .c).o"
done
# The link leaves unresolved symbols to the import (dynamic lookup, a version script), so a static library older than the headers the
# wrappers were generated from would only fail when the module loads. Every rx_ / rw_ function the objects call must be defined by it.
# The static library is link-time-optimised bitcode, which only LLVM's nm reads: NM, else llvm-nm on PATH, else the one beside
# CLANG_TIDY.
nm=${NM:-}
[ -n "$nm" ] || nm=$(command -v llvm-nm || true)
if [ -z "$nm" ] && [ -n "${CLANG_TIDY:-}" ] && [ -x "$(dirname "$CLANG_TIDY")/llvm-nm" ]; then
  nm=$(dirname "$CLANG_TIDY")/llvm-nm
fi
[ -n "$nm" ] || { echo "build.sh: no llvm-nm to read $lib; set NM to it" >&2; exit 1; }
"$nm" -u "$here/build/_aerie.o" "$here/build/types.o" "$here/build/door.o" "$here/build/loader.o" |
  sed -n 's/^ *_\{0,1\}\(r[xw]_[A-Za-z0-9_]*\)$/\1/p' | sort -u > "$here/build/symbols_needed.txt"
"$nm" -g --defined-only "$lib" | sed -n 's/^.* [TDS] _\{0,1\}\(r[xw]_[A-Za-z0-9_]*\)$/\1/p' | sort -u > "$here/build/symbols_defined.txt"
missing=$(comm -23 "$here/build/symbols_needed.txt" "$here/build/symbols_defined.txt")
if [ -n "$missing" ]; then
  echo "build.sh: $lib does not define: $(echo $missing | tr '\n' ' ')" >&2
  echo "build.sh: it is older than the headers the wrappers are generated from; rebuild it: (cd $raptor && cargo build --release)" >&2
  exit 1
fi
case $(uname -s) in
  Darwin) shared=-dynamiclib; ext=dylib ;;
  *) shared=-shared; ext=so ;;
esac
if [ "$ext" = dylib ]; then
  # shellcheck disable=SC2086
  clang $san $shared -o "$module" "$here/build/_aerie.o" "$here/build/types.o" "$here/build/door.o" "$here/build/loader.o" "$manifest_lib" "$lib" \
    -Wl,-exported_symbol,_PyInit__aerie -Wl,-dead_strip -Wl,-undefined,dynamic_lookup
  codesign -v "$module" && echo "codesign -v ok"
else
  printf '{\n  global:\n    PyInit__aerie;\n  local:\n    *;\n};\n' > "$here/build/aerie.map"
  # shellcheck disable=SC2086
  clang $san $shared -o "$module" "$here/build/_aerie.o" "$here/build/types.o" "$here/build/door.o" "$here/build/loader.o" "$manifest_lib" "$lib" \
    -Wl,--version-script="$here/build/aerie.map" -Wl,--gc-sections -lm -ldl
fi
# a backend folder whose library has the wrong door number, for the entry's refusal test
mkdir -p "$here/build/abi1"
printf '{"name": "abi1", "version": "0.0.0", "targets": []}\n' > "$here/build/abi1/aerie.json"
clang $shared -fPIC -std=c11 -I"$repo/contract" -I"$inc" -o "$here/build/abi1/libaerie_abi1.$ext" "$here/fixture/abi1.c"
# a third backend's folder: a library of its own name serving one target, for the rows that find a backend by path
mkdir -p "$here/build/third"
printf '{"name": "third", "version": "0.0.0", "targets": [{"request": "tpu", "about": "a third-party target", "cut": "follows", "entry": "host", "format": "host"}]}\n' \
  > "$here/build/third/aerie.json"
clang $shared -fPIC -std=c11 -Wall -Wextra -Werror -I"$repo/contract" -I"$inc" -o "$here/build/third/libaerie_third.$ext" "$here/fixture/third.c"
# the unit libraries of the door's own fixtures (units; a recorded loop and its reverse; a recorded graph and its reverse; matrix-product units), for the binding's tests of the door calls
clang $shared -fPIC -std=c11 -I"$eagle" -o "$here/build/libfixture_unit.$ext" "$eagle/eagle/door/test/fixture_unit.c"
clang $shared -fPIC -std=c11 -I"$eagle" -o "$here/build/libfixture_reverse.$ext" "$eagle/eagle/door/test/fixture_reverse.c"
clang $shared -fPIC -std=c11 -I"$eagle" -o "$here/build/libfixture_graph.$ext" "$eagle/eagle/door/test/fixture_graph.c"
# The device rows of the binding's tests need the door's device fixtures (device images in the unit library). They are built by the
# door's own recipes when the cuda library found a CUDA toolkit: the root is the one its build script reports (the one discovery).
# Without a toolkit the host-only gemm fixture is built and the device fixture is absent; test_door.py then says its device rows were not run.
cargo_build "$here/build/cuda_messages.json" --manifest-path "$repo/Cargo.toml" -p aerie_cuda --message-format=json
cuda_root=$("$PYTHON" -c 'import json, sys
for line in sys.stdin:
    message = json.loads(line)
    if message.get("reason") == "build-script-executed":
        for name, value in message.get("env", []):
            if name == "AERIE_CUDA_TOOLKIT_ROOT":
                print(value)' < "$here/build/cuda_messages.json")
if [ -n "$cuda_root" ]; then
  make -C "$eagle/eagle/door" CUDA="$cuda_root" CXX="${CXX:-g++}" INTEGERS_DIR="$raptor/rs/core/include" OUT="$here/build" "$here/build/libfixture_device.$ext" "$here/build/libfixture_gemm.$ext"
else
  clang $shared -fPIC -std=c11 -I"$eagle" -o "$here/build/libfixture_gemm.$ext" "$eagle/eagle/door/test/fixture_gemm.c"
fi
"$gen" --check $hdrs --header "$repo/contract/aerie.h" --door-header "$eagle/eagle/door/eg_door.h" --door-source "$here/template/door.c" \
  --template "$here/template" --generated "$here/build/_aerie.c" --ext "$module"
# the module must load: a link gap fails here, not in a later caller. On macOS a module built with ThreadSanitizer loads only into
# an interpreter started with the sanitizer's runtime: ci/binding_tsan.sh starts one so and loads it there first.
if [ -n "$san" ] && [ "$(uname -s)" = Darwin ]; then
  echo "build.sh: the sanitized module is loaded by ci/binding_tsan.sh"
else
  PYTHONPATH="$here/build" "$PYTHON" -c "import _aerie"
fi
