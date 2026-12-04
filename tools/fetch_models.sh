#!/usr/bin/env bash
# Download the optional ONNX models img2cycle can use.
#
# Models are never bundled with the library: they are fetched here for local
# use, and at runtime in a browser (serve them from R2/CDN, not the bundle).
#
#   ./tools/fetch_models.sh            # everything
#   ./tools/fetch_models.sh u2netp     # just one
#   ./tools/fetch_models.sh bisenet    # just one
set -euo pipefail

DIR="${IMG2CYCLE_MODELS:-$(cd "$(dirname "$0")/.." && pwd)/models}"
mkdir -p "$DIR"

U2NETP_URL="https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
U2NETP_SHA="8e83ca70e441ab06c318d82300c84806e1d63b58e3d9f1d1a4c9d1c8c7f9d4a2"

BISENET_URL="https://huggingface.co/thedemons/mirayu-models/resolve/main/bisenet-resnet18-celebamask/bisenet_resnet18.onnx"
BISENET_SHA="0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f"

fetch() {
  local name="$1" url="$2" sha="$3"
  local out="$DIR/$name"
  if [[ -f "$out" ]]; then
    echo "✓ $name already present"
    return
  fi
  echo "↓ $name"
  curl -sSL --fail -o "$out.part" "$url"
  mv "$out.part" "$out"
  echo "  $(du -h "$out" | cut -f1)  sha256=$(sha256sum "$out" | cut -d' ' -f1)"
  if [[ -n "$sha" ]]; then
    actual=$(sha256sum "$out" | cut -d' ' -f1)
    if [[ "$actual" != "$sha" ]]; then
      echo "  ⚠ checksum differs from the recorded one; inspect before use" >&2
    fi
  fi
}

want="${1:-all}"
case "$want" in
  all)     fetch u2netp.onnx "$U2NETP_URL" "" ; fetch bisenet_resnet18.onnx "$BISENET_URL" "$BISENET_SHA" ;;
  u2netp)  fetch u2netp.onnx "$U2NETP_URL" "" ;;
  bisenet|face) fetch bisenet_resnet18.onnx "$BISENET_URL" "$BISENET_SHA" ;;
  *) echo "usage: $0 [all|u2netp|bisenet]" >&2; exit 1 ;;
esac

# The export carries two training-only auxiliary heads that cost ~23% of
# inference time. Strip them once, into a *_main.onnx next to the original.
if [[ -f "$DIR/bisenet_resnet18.onnx" ]]; then
  if [[ ! -f "$DIR/bisenet_resnet18_main.onnx" ]]; then
    py="$(dirname "$0")/../.venv/bin/python"
    [[ -x "$py" ]] || py="$(command -v python3 || true)"
    if [[ -n "$py" ]]; then
      if "$py" -c "import onnx" >/dev/null 2>&1; then
        "$py" "$(dirname "$0")/prune_face_model.py" \
          "$DIR/bisenet_resnet18.onnx" "$DIR/bisenet_resnet18_main.onnx"
      else
        echo "  (skipped prune: install onnx to get a 23% faster model)"
      fi
    fi
  else
    echo "✓ bisenet_resnet18_main.onnx already present"
  fi
fi

echo
echo "models in $DIR"
echo "note: bisenet_resnet18.onnx is ~53 MB — serve it from R2/CDN in"
echo "      production, since Cloudflare Pages caps a single file at 25 MiB."
