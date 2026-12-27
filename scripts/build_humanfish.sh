#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SF_DIR="$ROOT/stockfish"
PATCH="$ROOT/patches/humanfish.patch"
ARCH="${1:-x86-64-avx2}"

if [ ! -d "$SF_DIR" ]; then
    echo "Cloning Stockfish into $SF_DIR..."
    git clone --depth 1 https://github.com/official-stockfish/Stockfish.git "$SF_DIR"
fi

if ! git -C "$SF_DIR" apply --check --reverse "$PATCH" >/dev/null 2>&1; then
    echo "Applying HumanFish patch..."
    git -C "$SF_DIR" apply "$PATCH"
else
    echo "HumanFish patch already applied."
fi

echo "Building HumanFish (ARCH=$ARCH)..."
make -C "$SF_DIR/src" -j"$(nproc)" build ARCH="$ARCH"

mkdir -p "$ROOT/bin"
cp "$SF_DIR/src/stockfish" "$ROOT/bin/humanfish"
cp "$SF_DIR/src/"*.nnue "$ROOT/bin/" 2>/dev/null || true

echo "Done! Binary ready at: $ROOT/bin/humanfish"
