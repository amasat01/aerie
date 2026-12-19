#!/bin/sh
# The header trees the cuda library embeds, pruned into <out>/<aether|eagle|facts|rtc>; ci/prepare_headers.sh runs it from the repository root.
# The runtime compiler has no system C++ headers: the library serves it aether's shims of them under their bare standard names and
# eagle's layout header under the name the unit includes. The offline compiler never sees the rtc tree (it would shadow the host's
# own standard headers), so it is no include root of any other tree.
# Usage: sh backends/cuda/headers.sh <out> <aether checkout> <eagle checkout>
set -e
out=$1; aether=$2; eagle=$3
sh ci/headers.sh device ../aether/rs/writers/src:components/lowering/src "$aether" "$eagle" ../raptor/rs/wings/cards/cuda "$out"
echo "== runtime compiler shims (files, bytes)"
rtc=$out/rtc
rm -rf "$rtc"; mkdir -p "$rtc/plugin"
for shim in cstddef cstdint type_traits utility concepts cmath atomic; do
  [ -f "$aether/rtc/$shim" ] || { echo "headers.sh: $aether/rtc/$shim is missing" >&2; exit 1; }
  cp "$aether/rtc/$shim" "$rtc/$shim"
done
# raptor's integer header is a C header too and includes <stdint.h>: the same shim serves that name
cp "$aether/rtc/cstdint" "$rtc/stdint.h"
cp "$eagle/plugin/gref_layout.h" "$rtc/plugin/gref_abi.h"
echo "rtc $(find "$rtc" -type f | wc -l | tr -d ' ') $(find "$rtc" -type f -print0 | xargs -0 cat | wc -c | tr -d ' ')"
