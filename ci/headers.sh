#!/bin/sh
# Prunes the header trees a library embeds to the headers its compiles include.
# Usage: sh ci/headers.sh <inputs.txt of the library> <aether checkout> <eagle checkout> <raptor wings cards folder> <out folder>
# Writes <out>/aether and <out>/eagle (include roots holding aether/ and eagle/ + plugin/) and <out>/facts (the library's
# raptor_facts.h), and prints "<tree> <files> <bytes>" for each. The entry headers are the #include lines of the sources of every aether and aerie crate the library's inputs.txt
# states (the writers of its own arm and the core, and the lowering), and every header of the trace arm (aether/raise), which the raise entry compiles; every header they
# reach by #include is copied, whatever condition guards the line.
set -e
inputs=$1; aether=$2; eagle=$3; cards=$4; out=$5
[ -n "$out" ] || { echo "usage: headers.sh <inputs.txt> <aether> <eagle> <cards> <out>" >&2; exit 2; }
# the source folder of each aether and aerie crate the list states; a folder that does not exist is refused by name
sources=
for crate in $(awk '$1 == "crate" { print $2 }' "$inputs"); do
  case $crate in
    aether/*) dir=$aether/${crate#aether/}/src ;;
    aerie/*) dir=${crate#aerie/}/src ;;
    *) continue ;;
  esac
  [ -d "$dir" ] || { echo "headers.sh: the crate $crate of $inputs has no source folder $dir" >&2; exit 1; }
  sources="$sources $dir"
done
rm -rf "$out"; mkdir -p "$out/aether" "$out/eagle" "$out/facts"
queue=$(mktemp); seen=$(mktemp); next=$(mktemp)
trap 'rm -f "$queue" "$seen" "$next"' EXIT
find $sources -name '*.rs' -print0 | xargs -0 cat | sed 's/\\"/"/g' | grep -oE '#include [<"](aether|eagle|plugin)/[^>"]+[>"]' | sed -E 's/#include [<"]([^>"]+)[>"]/\1/' | sort -u > "$queue"
(cd "$aether" && find aether/raise -type f -name '*.h') >> "$queue"
sort -u -o "$queue" "$queue"
# the root that holds a header named relative to an include root
find_root() { for r in "$aether" "$eagle"; do [ -f "$r/$1" ] && { echo "$r"; return 0; }; done; return 1; }
while [ -s "$queue" ]; do
  : > "$next"
  while read -r rel; do
    grep -qxF "$rel" "$seen" && continue
    root=$(find_root "$rel") || { echo "headers.sh: $rel is in neither checkout" >&2; exit 1; }
    echo "$rel" >> "$seen"
    case $root in "$aether") dest=$out/aether ;; *) dest=$out/eagle ;; esac
    mkdir -p "$dest/$(dirname "$rel")"; cp "$root/$rel" "$dest/$rel"
    dir=$(dirname "$rel")
    grep -oE '#[ ]*include[ ]*[<"][^>"]+[>"]' "$root/$rel" | sed -E 's/#[ ]*include[ ]*[<"]([^>"]+)[>"]/\1/' | while read -r inc; do
      if find_root "$inc" >/dev/null; then echo "$inc"; elif find_root "$dir/$inc" >/dev/null; then echo "$dir/$inc"; fi
    done >> "$next"
  done < "$queue"
  sort -u "$next" > "$queue"
done
cp "$cards/raptor_facts.h" "$out/facts/"
for tree in aether eagle facts; do
  files=$(find "$out/$tree" -type f | wc -l | tr -d ' ')
  bytes=$(find "$out/$tree" -type f -print0 | xargs -0 cat | wc -c | tr -d ' ')
  echo "$tree $files $bytes"
done
