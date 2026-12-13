#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p local/leela
sha=39d465076ed1bdeaf4f85b35c2b569f604daa60076cbee9bbaab359f92a7c1c4
dst=local/leela/39d46507.gz
check() { test "$(gzip -dc "$1" | shasum -a 256 | cut -d ' ' -f 1)" = "$sha"; }
if [[ -f "$dst" ]] && check "$dst"; then exit 0; fi
tmp=$(mktemp local/leela/download-XXXXXX)
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 3 --connect-timeout 20 "https://zero.sjeng.org/networks/$sha.gz" -o "$tmp"
check "$tmp"
mv "$tmp" "$dst"
