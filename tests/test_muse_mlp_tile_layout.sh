#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror \
    -I"$here/../tools/v100/muse-mlp-tile" "$here/test_muse_mlp_tile_layout.cpp" \
    -o "$tmp/muse-mlp-tile-layout-test"
"$tmp/muse-mlp-tile-layout-test"
