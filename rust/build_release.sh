#!/usr/bin/env bash
set -euo pipefail

RUST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST_DIR="$RUST_DIR/dist"
TARGET_DIR="${CARGO_TARGET_DIR:-$RUST_DIR/target}"

cd "$RUST_DIR"
CARGO_TARGET_DIR="$TARGET_DIR" cargo build --release

mkdir -p "$DIST_DIR"
cp "$TARGET_DIR/release/ai_agent_studio" "$DIST_DIR/ai_agent_studio"
chmod +x "$DIST_DIR/ai_agent_studio"

echo "[OK] Binaire genere dans : $DIST_DIR/ai_agent_studio"
