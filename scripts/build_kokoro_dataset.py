#!/usr/bin/env python3
"""Generate a clean 24 kHz synthetic dataset with Kokoro-82M and extract
tiny-voca acoustic features in parallel across CPU workers."""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from tiny_voca.config import Config
from tiny_voca.journal import atomic_json
from tiny_voca.prepare import MIN_FRAMES, extract

_PIPE = None
_CFG = None
_VOICE = None
_SPEAKER_NAME = None
_SAVE_WAVS = False


def _init_worker(cfg_dict, voice, speaker_name, save_wavs):
    global _PIPE, _CFG, _VOICE, _SPEAKER_NAME, _SAVE_WAVS
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from kokoro import KPipeline

    _CFG = Config.from_dict(cfg_dict)
    _VOICE = voice
    _SPEAKER_NAME = speaker_name
    _SAVE_WAVS = save_wavs
    _PIPE = KPipeline(lang_code=voice[0], repo_id="hexgrad/Kokoro-82M", device="cpu")


def _process_one(task):
    split, idx, uid, text, out_dir, wav_dir = task
    c = _CFG
    name = hashlib.sha256(uid.encode()).hexdigest() + ".pt"
    feat_path = Path(out_dir) / split / name
    try:
        chunks = [audio for _, _, audio in _PIPE(text, voice=_VOICE, speed=1.0)]
        if not chunks:
            return None
        wave = np.concatenate(chunks).astype(np.float32)
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        peak = float(np.max(np.abs(wave))) if wave.size else 0.0
        if peak < 1e-4:
            return None
        if peak > 0.99:
            wave = wave * (0.99 / peak)
        frames = math.ceil(len(wave) / c.hop)
        if not MIN_FRAMES <= frames <= c.max_frames:
            return None
        if _SAVE_WAVS and wav_dir:
            sf.write(Path(wav_dir) / f"{uid}.wav", wave, c.sample_rate, subtype="PCM_16")
        sample = extract(wave, c)
        sample["speaker"] = c.speakers.index(_SPEAKER_NAME)
        tmp = feat_path.with_suffix(".pt.tmp")
        torch.save(sample, tmp)
        os.replace(tmp, feat_path)
        return {
            "record_key": f"0:{idx}",
            "id": uid,
            "path": f"{split}/{name}",
            "acoustic": c.acoustic_fingerprint,
            "text_hash": hashlib.sha256(text.strip().encode()).hexdigest(),
            "text": text,
            "speaker": _SPEAKER_NAME,
            "source_file": f"kokoro:{_VOICE}",
            "frames": frames,
            "provenance": {"teacher_model": "Kokoro-82M", "reference_audio": _VOICE},
        }
    except Exception:
        return None


def build_split(split, rows, cfg, out_dir, wav_dir, voice, speaker_name, workers, save_wavs):
    (out_dir / split).mkdir(parents=True, exist_ok=True)
    if save_wavs and wav_dir:
        wav_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (split, i, f"{voice}_{split}_{i:05d}", r["text"], str(out_dir), str(wav_dir) if wav_dir else "")
        for i, r in enumerate(rows)
    ]
    t0 = time.monotonic()
    accepted = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(cfg.to_dict(), voice, speaker_name, save_wavs)) as pool:
        for done, res in enumerate(pool.imap_unordered(_process_one, tasks, chunksize=4), 1):
            if res is not None:
                accepted.append(res)
            if done % 200 == 0 or done == len(tasks):
                dt = time.monotonic() - t0
                hrs = sum(x["frames"] for x in accepted) * cfg.hop / cfg.sample_rate / 3600
                print(f"[{split}] {done}/{len(tasks)} done, accepted={len(accepted)} ({hrs:.2f}h) in {dt:.1f}s", flush=True)
    accepted.sort(key=lambda x: x["id"])
    with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    atomic_json(out_dir / f"{split}.preparation.json", {
        "identity": {"acoustic": cfg.acoustic_fingerprint, "voice": voice, "speakers": list(cfg.speakers)},
        "complete": True,
        "accepted": len(accepted),
        "rejected": len(tasks) - len(accepted),
    })
    return len(accepted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speaker", default="AF_HEART")
    parser.add_argument("--config", type=Path, default=Path("configs/af_heart.json"))
    parser.add_argument("--source-dir", type=Path, default=Path("data/text"))
    parser.add_argument("--output", type=Path, default=Path("data/features_af_heart"))
    parser.add_argument("--train-count", type=int, default=2500)
    parser.add_argument("--val-count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--save-wavs", action="store_true")
    args = parser.parse_args()

    cfg = Config(speakers=(args.speaker,))
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "features.json", {"fingerprint": cfg.acoustic_fingerprint, "fields": cfg.acoustic_config})

    train_rows = [json.loads(l) for l in (args.source_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (args.source_dir / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in train_rows if 25 <= len(r["text"]) <= 160][:args.train_count]
    val_rows = [r for r in val_rows if 25 <= len(r["text"]) <= 160][:args.val_count]

    wav_dir = args.output / "wavs" if args.save_wavs else None
    build_split("train", train_rows, cfg, args.output, wav_dir, args.voice, args.speaker, args.workers, args.save_wavs)
    build_split("validation", val_rows, cfg, args.output, wav_dir, args.voice, args.speaker, args.workers, args.save_wavs)


if __name__ == "__main__":
    main()
