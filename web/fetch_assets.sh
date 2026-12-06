#!/usr/bin/env bash
# Prepare web/public/assets for the ONNX Runtime Web demo using the bundled
# AF_HEART model and phonemizer data in this repository.
#
#   bash web/fetch_assets.sh [/path/to/dizione]
#
# If no dizione path is provided, the script locates the installed Python
# `dizione` package automatically.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

mkdir -p public/assets/phonemizer
cp "$ROOT/weights/af_heart/model.onnx" public/assets/model.onnx
cp "$ROOT/weights/af_heart/model.json" public/assets/config.json
for name in lexicon.tsv align.json g2p.json g2p.npz homographs.json LICENSE.cmudict LICENSE.homograph-data; do
  cp "$ROOT/weights/phonemizer/$name" "public/assets/phonemizer/$name"
done

rm -f public/assets/dizione.zip
if [ -n "${1:-}" ]; then
  DIZIONE_SRC="$1/src"
else
  PYTHON="${PYTHON:-python3}"
  DIZIONE_SRC="$("$PYTHON" -c 'import dizione, pathlib; print(pathlib.Path(dizione.__file__).resolve().parent.parent)')"
fi
(cd "$DIZIONE_SRC" && zip -q -r - dizione -x '*/__pycache__/*' '*.pyc' '*/.DS_Store' '*/built/*') > public/assets/dizione.zip
ls -lh public/assets public/assets/phonemizer
