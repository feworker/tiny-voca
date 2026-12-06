#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-mps}"
INIT_MODEL="${INIT_MODEL:-weights/tiny-voca.pt}"
SOURCE_DIR="${SOURCE_DIR:-data/text}"

export TINY_VOCA_FRONTEND=own
export DIZIONE_DATA="${DIZIONE_DATA:-$ROOT/weights/phonemizer}"
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 1. Generate clean 24 kHz synthetic speech (2,500 train + 100 val) via Kokoro-82M
#    and extract tiny-voca acoustic features in parallel.
"$PYTHON" scripts/build_kokoro_dataset.py \
  --voice af_heart \
  --speaker AF_HEART \
  --config configs/af_heart.json \
  --source-dir "$SOURCE_DIR" \
  --output data/features_af_heart \
  --train-count 2500 \
  --val-count 100 \
  --workers 6

# 2. Forced alignment (CTC)
rm -rf data/annotations_af_heart
"$PYTHON" -m tiny_voca.annotate \
  --config configs/af_heart.json \
  --features data/features_af_heart \
  --output data/annotations_af_heart \
  --dataset-revision kokoro-af-heart-2600 \
  --splits train validation \
  --device "$DEVICE"

# 3. Fine-tune from official weights/tiny-voca.pt (seeding speaker from F2 slot 0)
rm -rf runs/af_heart
"$PYTHON" -m tiny_voca.train \
  --config configs/af_heart.json \
  --train data/annotations_af_heart/train.jsonl \
  --validation data/annotations_af_heart/validation.jsonl \
  --output runs/af_heart \
  --init-model "$INIT_MODEL" \
  --init-voice-index 0 \
  --device "$DEVICE" \
  --batch-frames 6000 \
  --learning-rate 1.5e-4 \
  --warmup 300 \
  --lr-half-life 12000 \
  --teacher-hold 0 --teacher-ramp 1 --teacher-final 0 \
  --gan-start 1000 --gan-ramp 1000 --gan-ratio 0.5 \
  --steps 12000 \
  --save-every 1000 \
  --keep-every 4000 \
  --max-seconds 28800
