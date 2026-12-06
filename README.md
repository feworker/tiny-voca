# tiny-voca (+ AF_HEART)

A fork of [`n4ze3m/tiny-voca`](https://github.com/n4ze3m/tiny-voca) that preserves the original **`F2`** and **`M2`** voices untouched and **adds a third voice, `AF_HEART`** (4.5M parameters, 24 kHz) across **PyTorch**, **ONNX Runtime**, **Plain JavaScript (GGUF)**, and the **Browser Web Demo**.

## Voices

| Voice | Description | Source / Weights |
| --- | --- | --- |
| **`F2`** (original) | American English female | Official `n4ze3m/tiny-voca` (bundled in [`js/tiny-voca.gguf`](js/tiny-voca.gguf)) |
| **`M2`** (original, default) | American English male | Official `n4ze3m/tiny-voca` (bundled in [`js/tiny-voca.gguf`](js/tiny-voca.gguf)) |
| **`AF_HEART`** (added) | American English female (warm, natural) | Fine-tuned locally from `tiny-voca` on Apache-2.0 [`Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) `af_heart` ([PyTorch](weights/af_heart/inference.pt) · [ONNX](weights/af_heart/model.onnx) · [GGUF](js/tiny-voca-af-heart.gguf)) |

## What's Added in This Fork

- **Bundled Ready-to-Run Artifacts**:
  - Plain-JS self-contained GGUFs (Q8_0 weights + full `dizione` phonemizer):
    - [`js/tiny-voca.gguf`](js/tiny-voca.gguf) (7.6 MB — original `F2` & `M2`)
    - [`js/tiny-voca-af-heart.gguf`](js/tiny-voca-af-heart.gguf) (7.6 MB — added `AF_HEART`)
  - `AF_HEART` PyTorch checkpoint: [`weights/af_heart/inference.pt`](weights/af_heart/inference.pt) (17 MB)
  - `AF_HEART` optimized ONNX graph + metadata: [`weights/af_heart/model.onnx`](weights/af_heart/model.onnx) (21.4 MB, **265x real-time** on 4 CPU threads: 23.8 ms for 6.3 s of audio) & [`weights/af_heart/model.json`](weights/af_heart/model.json)
  - Bundled `dizione` English phonemizer dictionary & G2P: [`weights/phonemizer/`](weights/phonemizer/) (5.2 MB)
  - `AF_HEART` sample WAVs: [`samples/af_heart_sample.wav`](samples/af_heart_sample.wav) · [`samples/af_heart_long.wav`](samples/af_heart_long.wav)
- **Demo Integration (All 3 Voices)**:
  - `js/index.html` & `js/say.mjs`: keeps `F2` and `M2` (default) and adds `AF_HEART`, all offline-ready via the two bundled GGUFs.
  - `web/public/index.html` & `web/public/worker.js`: keeps `F2` and `M2` (default) and adds `AF_HEART` as the 3rd radio option (lazy-loads `assets/af_heart/model.onnx` on demand).
- **Apple Silicon MPS & Fine-Tuning Support**:
  - `src/tiny_voca/model.py`: offloads float64 `pulse_train` phase accumulation on MPS (`cos=1.000000` parity vs CPU).
  - `src/tiny_voca/train.py`: adds `--init-model` and `--init-voice-index` to fine-tune directly from exported inference checkpoints into new speaker layouts.
  - `src/tiny_voca/infer.py`: supports arbitrary speaker names defined in checkpoint configs instead of hardcoding `F2`/`M2`.
  - `src/tiny_voca/annotate.py`: allows 2-split (`train`, `validation`) annotation runs to complete cleanly.
  - `scripts/export_gguf.py`: exports any inference checkpoint + `dizione` phonemizer into a single ~7.6 MB GGUF for the plain-JS runtime.

---

## Try the Demos

### 1. Instant Plain-JavaScript Browser Demo (`F2`, `M2`, `AF_HEART` Bundled)

No build step, no npm install, no Python runtime, no external downloads:

```bash
git clone https://github.com/feworker/tiny-voca.git
cd tiny-voca/js
python3 -m http.server 8000
```

Open **http://localhost:8000** — pick **`F2`**, **`M2`** (default), or **`AF_HEART`**, and click **Play**.

Or run from the command line with Node or Bun:

```bash
node js/say.mjs "Hello! This is M2." --voice M2 --output hello_m2.wav
node js/say.mjs "Hello! This is F2." --voice F2 --output hello_f2.wav
node js/say.mjs "Hello! This is AF_HEART." --voice AF_HEART --output hello_af_heart.wav
```

See [js/README.md](js/README.md) for details.

### 2. ONNX Runtime Web Demo (`web/`)

Serves original **`F2`** and **`M2`** alongside the added **`AF_HEART`** voice:

```bash
pip install -e ".[own]"
bash web/fetch_assets.sh
cd web && npx wrangler dev   # or: python3 -m http.server 8080 -d web/public
```

---

## Python & ONNX Usage

### PyTorch CLI

```bash
pip install -e ".[own]"
export TINY_VOCA_FRONTEND=own
export DIZIONE_DATA="$PWD/weights/phonemizer"

# Added AF_HEART voice (bundled in-repo)
python -m tiny_voca.infer \
  --checkpoint weights/af_heart/inference.pt \
  --voice AF_HEART \
  --text "Hello! This is a clean twenty four kilohertz voice sample generated locally." \
  --output hello_af_heart.wav

# Original F2 / M2 voices (after downloading official weights/tiny-voca.pt)
hf download n4ze3m/tiny-voca tiny-voca.pt --local-dir weights
python -m tiny_voca.infer \
  --checkpoint weights/tiny-voca.pt \
  --voice M2 \
  --text "Hello! This is tiny voca." \
  --output hello_m2.wav
```

| Option | Default | Meaning |
|---|---|---|
| `--text-file` | | Read the text from a file instead of `--text` |
| `--voice` | First voice in checkpoint | `F2`, `M2`, `AF_HEART`, or any custom checkpoint voice |
| `--speed` | `1.0` | Speaking rate |
| `--pitch-shift` | `0` | Raise or lower pitch in log-F0 (`0.058` ≈ 1 semitone) |
| `--pitch-range` | `1.0` | Scale pitch expressiveness around the mean |

### ONNX Runtime (CPU, No PyTorch Required)

```python
import os
import numpy as np
import onnxruntime as ort
import soundfile as sf

os.environ["DIZIONE_DATA"] = "weights/phonemizer"
import dizione

sess = ort.InferenceSession("weights/af_heart/model.onnx", providers=["CPUExecutionProvider"])
p = dizione.phonemize("Hello! This is AF_HEART running in ONNX Runtime.")
audio, _ = sess.run(None, {
    "tokens": np.array([p.ids], dtype=np.int64),
    "stress": np.array([p.stress], dtype=np.int64),
    "voice": np.array([0], dtype=np.int64),
    "speed": np.array([1.0], dtype=np.float32),
    "pitch_shift": np.array([0.0], dtype=np.float32),
    "pitch_range": np.array([1.0], dtype=np.float32),
})
sf.write("hello_onnx.wav", np.clip(audio[0], -0.99, 0.99), 24000)
```

### Exporting Custom Voices (ONNX & GGUF)

```bash
# Optimized ONNX (~21.4 MB, opset 16+)
python -m tiny_voca.export --checkpoint weights/af_heart/inference.pt --output weights/af_heart/model.onnx --optimized

# Self-contained Q8_0 GGUF (~7.6 MB) for js/index.html and js/say.mjs
python scripts/export_gguf.py --checkpoint weights/af_heart/inference.pt --phonemizer weights/phonemizer --output js/tiny-voca-af-heart.gguf
```

---

## `AF_HEART` Training Recipe & Metrics

Reproducible scripts are included in [`configs/af_heart.json`](configs/af_heart.json), [`scripts/build_kokoro_dataset.py`](scripts/build_kokoro_dataset.py), and [`scripts/run_af_heart_finetune.sh`](scripts/run_af_heart_finetune.sh).

- **Teacher**: `hexgrad/Kokoro-82M` (`af_heart`, Apache-2.0) — 2,498 train + 100 validation utterances (4.66 hours at 24 kHz).
- **Initialization**: Official `n4ze3m/tiny-voca` inference checkpoint (step 104,737), speaker embeddings seeded from `F2` (`--init-voice-index 0`).
- **Training**: 12,000 steps on Apple M5 Pro (`mps`, `batch_frames=6000`, `lr=1.5e-4`, `warmup=300`, `gan_start=1000`, `gan_ramp=1000`, `gan_ratio=0.5`, wall time 2h 27m).

| Metric (Validation, Step 12,000) | Value |
| --- | :---: |
| `val_predicted_mel` | `0.3963` |
| `val_teacher_forced_mel` | `0.3863` |
| `val_predicted_stft` | `1.0675` |
| `val_pitch_error` | `1.174` semitones |
| `val_voicing_accuracy` | `96.70%` |
| `val_duration_length_error` | `3.55%` |
| Silence noise floor | `-116 dB` |

More architecture details are in [docs/model.md](docs/model.md).

## Tests

```bash
DIZIONE_DATA="$PWD/weights/phonemizer" PYTHONPATH=src:tests python -m unittest discover -s tests
```

## License & Attribution

- **Code & Weights**: Apache-2.0 (inherited from upstream [`n4ze3m/tiny-voca`](https://github.com/n4ze3m/tiny-voca) and teacher [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M)).
- **Phonemizer**: [`n4ze3m/dizione`](https://github.com/n4ze3m/dizione) (see [`weights/phonemizer/LICENSE.cmudict`](weights/phonemizer/LICENSE.cmudict) and [`weights/phonemizer/LICENSE.homograph-data`](weights/phonemizer/LICENSE.homograph-data)).

### Upstream Citation

```bibtex
@software{nazeem2026tinyvoca,
  author = {Nazeem, Muhammed},
  title  = {tiny-voca: a 4.5M-parameter two-voice English text-to-speech model},
  year   = {2026},
  url    = {https://huggingface.co/n4ze3m/tiny-voca}
}
```
