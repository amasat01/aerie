#!/bin/sh
# The header trees the cpu library embeds, pruned into <out>/<aether|eagle|facts>; ci/prepare_headers.sh runs it from the repository root.
# Usage: sh backends/cpu/headers.sh <out> <aether checkout> <eagle checkout>
set -e
sh ci/headers.sh host ../aether/rs/writers/src:components/lowering/src "$2" "$3" ../raptor/rs/wings/cards/cpu "$1"
