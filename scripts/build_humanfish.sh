#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SF_DIR="$ROOT/stockfish"
PATCH="$ROOT/patches/humanfish.patch"
ARCH="${1:-x86-64-avx2}"
REV=288d1d9fddece1bad83f05e7415bd9010a7ba8bb

if [ ! -d "$SF_DIR" ]; then
    git init "$SF_DIR"
    git -C "$SF_DIR" remote add origin https://github.com/official-stockfish/Stockfish.git
    git -C "$SF_DIR" fetch --depth 1 origin "$REV"
    git -C "$SF_DIR" checkout --detach FETCH_HEAD
fi

if ! git -C "$SF_DIR" apply --check --reverse "$PATCH" >/dev/null 2>&1; then
    # Upgrade exact older builds only. Normalize empty patch context lines.
    if ! git -C "$SF_DIR" apply --check "$PATCH" >/dev/null 2>&1; then
        temp=$(mktemp -d)
        trap 'rm -rf "$temp"' EXIT
        git -C "$SF_DIR" diff HEAD > "$temp/previous.patch"
        git -C "$ROOT" show 5de5e16:patches/humanfish.patch > "$temp/v2" 2>/dev/null || true
        sed 's/^ $//' "$temp/previous.patch" > "$temp/normalized"
        if ! cmp -s "$temp/v2" "$temp/previous.patch" &&
           ! cmp -s "$ROOT/patches/humanfish-v3.patch" "$temp/normalized"; then
            echo "Stockfish has incompatible changes. Preserving the checkout." >&2
            exit 1
        fi
        git -C "$SF_DIR" apply --reverse "$temp/previous.patch"
        if ! git -C "$SF_DIR" apply "$PATCH"; then
            git -C "$SF_DIR" apply "$temp/previous.patch"
            exit 1
        fi
    else
        git -C "$SF_DIR" apply "$PATCH"
    fi
fi

make -C "$SF_DIR/src" -j"$(nproc)" build ARCH="$ARCH"
mkdir -p "$ROOT/bin"
cp "$SF_DIR/src/stockfish" "$ROOT/bin/humanfish"
cp "$SF_DIR/src/"*.nnue "$ROOT/bin/" 2>/dev/null || true
echo "Done! Binary ready at: $ROOT/bin/humanfish"
