#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tmp third_party weights
export TMPDIR="$PWD/.tmp"
PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -m pip install --no-cache-dir 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu128
"$PYTHON" -m pip install -e '.[learned]'
REPO=third_party/GeoTransformer
COMMIT=e7a135af4c318ff3b8d7f6c963df094d7e4ea540
if [ ! -d "$REPO" ]; then
  git clone https://github.com/qinzheng93/GeoTransformer.git "$REPO"
  git -C "$REPO" checkout --detach "$COMMIT"
fi
test "$(git -C "$REPO" rev-parse HEAD)" = "$COMMIT"
PATCH="$PWD/scripts/geo_cpu_build.patch"
if git -C "$REPO" apply --check "$PATCH" 2>/dev/null; then
  git -C "$REPO" apply "$PATCH"
else
  git -C "$REPO" apply --reverse --check "$PATCH"
fi
WEIGHTS=weights/geotransformer-kitti.pth.tar
if [ ! -f "$WEIGHTS" ]; then
  curl --fail --location --retry 3 \
    https://github.com/qinzheng93/GeoTransformer/releases/download/1.0.0/geotransformer-kitti.pth.tar \
    -o "$WEIGHTS.partial"
  mv "$WEIGHTS.partial" "$WEIGHTS"
fi
printf '%s  %s\n' 39cd6a01de6430c656eb8c9d67997f334f0a38c446dd8884b16a654e2b233237 "$WEIGHTS" | sha256sum --check
MAX_JOBS=2 "$PYTHON" scripts/build_geo_extension.py "$REPO" build_ext --inplace
