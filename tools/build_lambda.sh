#!/usr/bin/env bash
# Build the img2cycle Lambda artifact: a zip containing `bootstrap` + models.
#
# The only non-obvious part is the glibc pin. A normal release build on a
# rolling distro links against glibc 2.43/2.44, while Amazon Linux 2023 (the
# runtime) has 2.34, so the binary would fail to start. `cargo zigbuild` with
# the `.2.34` target suffix refuses to emit newer symbols. See AGENTS.md.
#
# Requires (one-time, no root):
#   uv pip install --python .venv/bin/python ziglang
#   cargo install cargo-zigbuild --locked --version 0.24.1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TARGET="x86_64-unknown-linux-gnu"
GLIBC="2.34"
BIN="target/$TARGET/release/bootstrap"
OUT_DIR="target/lambda"
ZIP="$OUT_DIR/img2cycle-lambda.zip"

FACE_MODEL="models/bisenet_resnet18_main.onnx"
SEGMENT_MODEL="models/u2netp.onnx"

say() { printf '\n== %s\n' "$*"; }

# --- toolchain -------------------------------------------------------------
ZIG_DIR="$(ls -d "$ROOT"/.venv/lib/python*/site-packages/ziglang 2>/dev/null | head -1 || true)"
if [ -z "$ZIG_DIR" ]; then
    echo "error: zig not found in .venv. Install it (no root needed):" >&2
    echo "  uv pip install --python .venv/bin/python ziglang" >&2
    exit 1
fi
export PATH="$ZIG_DIR:$HOME/.cargo/bin:$PATH"

command -v cargo-zigbuild >/dev/null 2>&1 || {
    echo "error: cargo-zigbuild not installed. Run:" >&2
    echo "  cargo install cargo-zigbuild --locked --version 0.24.1" >&2
    exit 1
}

say "toolchain"
echo "zig           : $(zig version)"
echo "cargo-zigbuild: $(cargo-zigbuild --version)"

# --- models ----------------------------------------------------------------
for model in "$FACE_MODEL" "$SEGMENT_MODEL"; do
    if [ ! -f "$model" ]; then
        echo "error: $model missing. Run ./tools/fetch_models.sh" >&2
        exit 1
    fi
done

# --- build -----------------------------------------------------------------
say "building (glibc pinned to $GLIBC)"
cargo zigbuild --release --target "$TARGET.$GLIBC" -p img2cycle-lambda

# --- verify ABI ------------------------------------------------------------
# This is the gate, not a formality: an unpinned build runs fine on this host
# and dies on Lambda with a symbol version error.
say "verifying glibc"
HIGHEST="$(objdump -T "$BIN" | grep -oE 'GLIBC_2\.[0-9]+' | sort -Vu | tail -1)"
echo "highest required: $HIGHEST"
if [ "$HIGHEST" != "GLIBC_$GLIBC" ]; then
    echo "error: artifact requires $HIGHEST, expected GLIBC_$GLIBC." >&2
    echo "       Do NOT deploy this binary." >&2
    exit 1
fi
if objdump -T "$BIN" | grep -qE "GLIBC_2\.(3[5-9]|[4-9][0-9])"; then
    echo "error: symbols newer than glibc $GLIBC are present." >&2
    exit 1
fi
echo "ok: nothing newer than $GLIBC"

# --- package ---------------------------------------------------------------
say "packaging"
rm -rf "$OUT_DIR/stage" "$ZIP"
mkdir -p "$OUT_DIR/stage/models"
cp "$BIN" "$OUT_DIR/stage/bootstrap"
chmod +x "$OUT_DIR/stage/bootstrap"
cp "$FACE_MODEL" "$OUT_DIR/stage/models/"
cp "$SEGMENT_MODEL" "$OUT_DIR/stage/models/"

# Deflate, like Lambda does. `bootstrap` must sit at the zip root.
( cd "$OUT_DIR/stage" && zip -9 -r -q "../$(basename "$ZIP")" . )

UNZIPPED="$(du -sb --apparent-size "$OUT_DIR/stage" | cut -f1)"
ZIPPED="$(stat -c%s "$ZIP")"
printf 'unzipped: %6.1f MiB  (limit 250 MB via S3)\n' "$(awk "BEGIN{print $UNZIPPED/1048576}")"
printf 'zipped  : %6.1f MiB  (limit  50 MB via console — upload via S3)\n' "$(awk "BEGIN{print $ZIPPED/1048576}")"

if [ "$UNZIPPED" -gt 262144000 ]; then
    echo "error: unzipped payload exceeds Lambda's 250 MB zip limit." >&2
    exit 1
fi

say "done"
echo "$ZIP"
echo
echo "Deploy:"
echo "  aws s3 cp $ZIP s3://<bucket>/img2cycle-lambda.zip"
echo "  aws lambda update-function-code --function-name img2cycle \\"
echo "      --s3-bucket <bucket> --s3-key img2cycle-lambda.zip"
