#!/usr/bin/env bash
# Build the native extension and drop it into src/tessera/ so the editable
# package picks it up as tessera._native. Requires a Rust toolchain + maturin.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"

MATURIN="${MATURIN:-maturin}"
[ -x ../.venv/bin/maturin ] && MATURIN=../.venv/bin/maturin

"$MATURIN" build --release
WHL=$(ls -t target/wheels/*.whl | head -1)
TMP=$(mktemp -d)
unzip -o -q "$WHL" -d "$TMP"
SO=$(find "$TMP" -name "_native*.so" | head -1)
cp "$SO" ../src/tessera/
rm -rf "$TMP"
echo "installed $(basename "$SO") -> src/tessera/"
