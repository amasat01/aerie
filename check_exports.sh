#!/bin/sh
# Each built library exports `aerie_v1` and, when it carries the runtime door, exactly the functions of that door's header (eagle's
# eg_door.h, under AERIE_EAGLE_SRC); a library without the door exports no door function. The cpu library carries the door when its
# manifest source states a runtime. A library whose source holds the @RUNTIME@ line carries it only when it was built with the toolchain
# for it (the cuda library with a CUDA toolkit, see its build.rs): the library itself says which mode it is in, by defining the door's
# first function, and the line printed for it names the mode that was checked, so a run that prints "without the device runtime"
# proves nothing about the device group.
# No library needs an OpenMP runtime, and no library exports or needs the CUDA runtime or driver API (the cuda library links its
# runtime statically and private, and loads cuBLAS and cuFFT at use). No rlib defines the entry. The rules are ci/export_rules.sh.
set -e
cd "$(dirname "$0")"
: "${AERIE_EAGLE_SRC:?set AERIE_EAGLE_SRC to the eagle source root: the door header names the functions a runtime exports}"
. ./ci/export_rules.sh
. ./ci/backends.sh
# the functions of the runtime door: `eg_status eg_<name>(` in its header
door_functions() { grep -oE '^eg_status +eg_[a-z0-9_]+\(' "$AERIE_EAGLE_SRC/eagle/door/eg_door.h" | sed -E 's/.*(eg_[a-z0-9_]+)\(/\1/'; }
refuse() { echo "$1" >&2; [ -z "$2" ] || printf '%s\n' "$2" >&2; exit 1; }
packages=
for id in $(backend_ids); do packages="$packages -p $(backend_library "$id")_door"; done
# shellcheck disable=SC2086
cargo build -j 2 --lib $packages >/dev/null
for id in $(backend_ids); do
  name=$(backend_library "$id")
  lib=$(ls target/debug/lib$name.dylib target/debug/lib$name.so 2>/dev/null | head -1)
  got=$(defined_names "$lib")
  mode=$(echo "$got" | door_mode)
  case $(backend_runtime "$id") in
    built) with_door=$([ "$mode" = "with the device runtime" ] && echo yes || echo no) ;;
    always) with_door=yes ;;
    *) with_door=no ;;
  esac
  want=aerie_v1
  if [ "$with_door" = yes ]; then want=$(printf 'aerie_v1\n%s\n' "$(door_functions)"); fi
  differ=$(echo "$got" | export_differences "$want")
  [ -z "$differ" ] || refuse "$name: the exported symbols differ from the door the library carries; extra or missing:" "$differ"
  # a backend library brings no threading runtime into the process that loads it
  bad=$({ echo "$got"; undefined_names "$lib"; } | openmp_symbols)
  [ -z "$bad" ] || refuse "$name: the library needs an OpenMP runtime (the symbols below)" "$bad"
  bad=$(needed_names "$lib" | forbidden_needed)
  [ -z "$bad" ] || refuse "$name: the library needs a runtime library that must stay out (a shared OpenMP or CUDA library):" "$bad"
  bad=$(echo "$got" | cuda_symbols)
  [ -z "$bad" ] || refuse "$name: the library exports CUDA runtime or driver symbols (the static runtime must stay private):" "$bad"
  line="$name: $(echo "$got" | wc -l | tr -d ' ') exported symbols: aerie_v1"
  [ "$with_door" = no ] || line="$line and the $(echo "$got" | grep -c '^eg_') functions of eagle-door/$(sed -n 's/^#define EG_DOOR_VERSION_MAJOR \([0-9]*\).*/\1/p' "$AERIE_EAGLE_SRC/eagle/door/eg_door.h")"
  [ "$(backend_runtime "$id")" != built ] || line="$line; mode checked: $mode"
  echo "$line"
done
# the rlibs other crates link define no entry symbol: the libraries then link into one test binary
for id in $(backend_ids); do
  name=$(backend_library "$id")
  for rlib in target/debug/deps/lib${name}_lib-*.rlib; do
    if nm -g "$rlib" 2>/dev/null | grep -q ' T _\{0,1\}aerie_v1$'; then echo "$name: the rlib defines aerie_v1" >&2; exit 1; fi
  done
done
