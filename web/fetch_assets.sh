#!/usr/bin/env bash
# Prepare web/public/assets for the ONNX Runtime Web demo with all 4 voices:
# original F2 & M2 plus the added AF_HEART and AM_FENRIR voices.
#
#   bash web/fetch_assets.sh [/path/to/dizione]
#
# F2/M2 ONNX weights are taken from local weights/ if present, otherwise fetched
# from Hugging Face (n4ze3m/tiny-voca). AF_HEART, AM_FENRIR, and phonemizer data
# are copied directly from this repository.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
BASE="https://huggingface.co/n4ze3m/tiny-voca/resolve/main"
TOKEN_FILE="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
PYTHON="${PYTHON:-python3}"

mkdir -p public/assets/phonemizer public/assets/af_heart public/assets/am_fenrir
get() {
  if [ -f "$TOKEN_FILE" ]; then
    curl -fsSL -H "Authorization: Bearer $(cat "$TOKEN_FILE")" -o "$2" "$BASE/$1"
  else
    curl -fsSL -o "$2" "$BASE/$1"
  fi
}

# 1. Original F2 & M2 model
if [ -f "$ROOT/weights/onnx/model.onnx" ] && [ -f "$ROOT/weights/config.json" ]; then
  cp "$ROOT/weights/onnx/model.onnx" public/assets/model.onnx
  cp "$ROOT/weights/config.json" public/assets/config.json
elif [ -f "$ROOT/weights/tiny-voca.pt" ]; then
  TINY_VOCA_FRONTEND=own DIZIONE_DATA="$ROOT/weights/phonemizer" PYTHONPATH="$ROOT/src" \
    "$PYTHON" -m tiny_voca.export --checkpoint "$ROOT/weights/tiny-voca.pt" --output public/assets/model.onnx --optimized
  mv public/assets/model.json public/assets/config.json
else
  get onnx/model.onnx public/assets/model.onnx
  get config.json public/assets/config.json
fi

# 2. Added AF_HEART & AM_FENRIR voices
cp "$ROOT/weights/af_heart/model.onnx" public/assets/af_heart/model.onnx
cp "$ROOT/weights/af_heart/model.json" public/assets/af_heart/config.json
cp "$ROOT/weights/am_fenrir/model.onnx" public/assets/am_fenrir/model.onnx
cp "$ROOT/weights/am_fenrir/model.json" public/assets/am_fenrir/config.json

# 3. Phonemizer data (bundled in weights/phonemizer)
for name in lexicon.tsv align.json g2p.json g2p.npz homographs.json LICENSE.cmudict LICENSE.homograph-data; do
  cp "$ROOT/weights/phonemizer/$name" "public/assets/phonemizer/$name"
done

# 4. Pack dizione Python package for Pyodide
rm -f public/assets/dizione.zip
if [ -n "${1:-}" ]; then
  DIZIONE_SRC="$1/src"
else
  DIZIONE_SRC="$("$PYTHON" -c 'import dizione, pathlib; print(pathlib.Path(dizione.__file__).resolve().parent.parent)')"
fi
(cd "$DIZIONE_SRC" && zip -q -r - dizione -x '*/__pycache__/*' '*.pyc' '*/.DS_Store' '*/built/*') > public/assets/dizione.zip
ls -lh public/assets public/assets/af_heart public/assets/am_fenrir public/assets/phonemizer
