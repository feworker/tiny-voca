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

# 1. Generate clean 24 kHz synthetic speech (4,000 train + 150 val) via Kokoro-82M
#    and extract tiny-voca acoustic features in parallel.
"$PYTHON" scripts/build_kokoro_dataset.py \
  --voice am_fenrir \
  --speaker AM_FENRIR \
  --config configs/am_fenrir.json \
  --source-dir "$SOURCE_DIR" \
  --output data/features_am_fenrir \
  --train-count 4000 \
  --val-count 150 \
  --workers 8

# 2. Forced alignment (CTC)
rm -rf data/annotations_am_fenrir
"$PYTHON" -m tiny_voca.annotate \
  --config configs/am_fenrir.json \
  --features data/features_am_fenrir \
  --output data/annotations_am_fenrir \
  --dataset-revision kokoro-am-fenrir-4150 \
  --splits train validation \
  --device "$DEVICE"

# 3. Fine-tune from official weights/tiny-voca.pt (seeding speaker from M2 slot 1)
#    Uses higher spectral weights, gentlest GAN ratio (0.20), and stronger feature
#    matching (60.0) to minimize voiced vocoder hiss.
rm -rf runs/am_fenrir
"$PYTHON" -m tiny_voca.train \
  --config configs/am_fenrir.json \
  --train data/annotations_am_fenrir/train.jsonl \
  --validation data/annotations_am_fenrir/validation.jsonl \
  --output runs/am_fenrir \
  --init-model "$INIT_MODEL" \
  --init-voice-index 1 \
  --device "$DEVICE" \
  --batch-frames 6000 \
  --learning-rate 1.2e-4 \
  --warmup 400 \
  --lr-half-life 10000 \
  --weights '{"stft": 3.0, "mel": 12.0}' \
  --teacher-hold 0 --teacher-ramp 1 --teacher-final 0 \
  --gan-start 2000 --gan-ramp 2000 --gan-ratio 0.20 --feature-matching 60.0 \
  --steps 14000 \
  --save-every 1000 \
  --keep-every 2000 \
  --max-seconds 28800
