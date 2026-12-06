#!/usr/bin/env python3
"""Export a tiny-voca inference checkpoint + dizione phonemizer into a single
self-contained GGUF v3 file readable by js/tiny-voca.js and js/say.mjs.

Example:
    python scripts/export_gguf.py \
        --checkpoint weights/af_heart/inference.pt \
        --phonemizer weights/phonemizer \
        --output js/tiny-voca-af-heart.gguf
"""

import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np
import torch

from tiny_voca.config import CHECKPOINT_FORMAT
from tiny_voca.text import CONSONANTS, SYMBOLS, VOWELS

PHONES = list(CONSONANTS) + list(VOWELS)
PHONE_TO_IDX = {p: i for i, p in enumerate(PHONES)}
MARKS = ("", "ˈ", "ˌ")
PACKED_LEXICON = "lexicon.packed.gz"

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8


def _u32(n: int) -> bytes:
    return struct.pack("<I", n)


def _u64(n: int) -> bytes:
    return struct.pack("<Q", n)


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return _u64(len(raw)) + raw


def _pad32(n: int) -> int:
    return ((n + 31) // 32) * 32


def pack_lexicon(tsv_text: str) -> bytes:
    """Match js/dizione/lexicon.js packLexicon byte-for-byte."""
    entries = [line.split("\t") for line in tsv_text.splitlines() if line]
    words = [w.encode("utf-8") for w, _ in entries]
    sounds = []
    for _, pron in entries:
        codes = []
        for unit in pron.split(" "):
            if not unit:
                continue
            stress = 1 if unit[0] == "ˈ" else (2 if unit[0] == "ˌ" else 0)
            phone = unit[1:] if stress else unit
            code = 1 + PHONE_TO_IDX[phone] + len(PHONES) * stress
            codes.append(code)
        sounds.append(bytes(codes))

    out = bytearray(struct.pack("<I", len(entries)))
    for seq in (words, sounds):
        prev = b""
        for item in seq:
            limit = min(len(item), len(prev), 255)
            same = 0
            while same < limit and item[same] == prev[same]:
                same += 1
            out.append(same)
            out.extend(item[same:])
            out.append(0)
            prev = item
    return gzip.compress(bytes(out), compresslevel=9)


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize float32 array into 32-value Q8_0 blocks (fp16 scale + 32 int8),
    matching js/pack.mjs and js/tiny-voca.js."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    pad = (-flat.size) % 32
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, 32)
    scales = (np.max(np.abs(blocks), axis=1) / 127.0).astype(np.float32)
    inv = np.where(scales > 0, np.float32(1.0) / np.where(scales > 0, scales, np.float32(1.0)), np.float32(0.0))
    scaled = blocks * inv[:, None]
    q = (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).clip(-127, 127).astype(np.int8)
    scales_f16 = scales.astype(np.float16).view(np.uint8).reshape(-1, 2)
    q_u8 = q.view(np.uint8)
    return np.concatenate([scales_f16, q_u8], axis=1).tobytes()


def find_dizione_tables(tables_arg: Path | None) -> Path:
    if tables_arg is not None:
        return tables_arg
    import dizione
    candidate = Path(dizione.__file__).resolve().parent / "data"
    if not candidate.exists():
        raise FileNotFoundError("Could not locate dizione data tables; pass --tables PATH")
    return candidate


def export_gguf(checkpoint: Path, phonemizer_dir: Path, tables_dir: Path, output: Path, quantize: bool = True) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT or "model" not in state:
        raise ValueError("Expected a tiny-voca inference checkpoint (format_version 4)")

    config_payload = {
        "model": state["config"],
        "vocab": {symbol: idx for idx, symbol in enumerate(SYMBOLS)},
    }

    embedded: dict[str, bytes] = {
        "config.json": json.dumps(config_payload, ensure_ascii=False).encode("utf-8"),
        f"phonemizer/{PACKED_LEXICON}": pack_lexicon((phonemizer_dir / "lexicon.tsv").read_text(encoding="utf-8")),
    }
    for name in ("align.json", "g2p.json", "homographs.json"):
        embedded[f"phonemizer/{name}"] = (phonemizer_dir / name).read_bytes()
    for path in sorted(tables_dir.glob("*.txt")):
        embedded[f"phonemizer/{path.name}"] = path.read_bytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    quantized_count = 0
    for name, tensor in state["model"].items():
        if name.endswith("_window"):
            continue
        arr = np.ascontiguousarray(tensor.detach().cpu().float().numpy())
        full_name = f"model/{name}"
        if quantize and arr.ndim == 2 and ".blocks." in full_name:
            tensors.append((full_name, arr.shape, GGML_TYPE_Q8_0, quantize_q8_0(arr)))
            quantized_count += 1
        else:
            tensors.append((full_name, arr.shape, GGML_TYPE_F32, arr.tobytes()))

    g2p_npz = np.load(phonemizer_dir / "g2p.npz")
    for name in g2p_npz.files:
        arr = np.ascontiguousarray(g2p_npz[name], dtype=np.float32)
        tensors.append((f"g2p/{name}", arr.shape, GGML_TYPE_F32, arr.tobytes()))

    file_names = list(embedded.keys())
    offsets = [0]
    for name in file_names:
        offsets.append(offsets[-1] + len(embedded[name]))
    file_blob = b"".join(embedded[name] for name in file_names)

    # Metadata KV pairs
    kvs = [
        _gguf_str("general.architecture") + _u32(GGUF_TYPE_STRING) + _gguf_str("tiny-voca"),
        _gguf_str("general.name") + _u32(GGUF_TYPE_STRING) + _gguf_str(f"tiny-voca-{'-'.join(state['config']['speakers'])}"),
        _gguf_str("general.alignment") + _u32(GGUF_TYPE_UINT32) + _u32(32),
        _gguf_str("audiocpp.embedded_files.names") + _u32(GGUF_TYPE_ARRAY) + _u32(GGUF_TYPE_STRING) + _u64(len(file_names))
        + b"".join(_gguf_str(n) for n in file_names),
        _gguf_str("audiocpp.embedded_files.offsets") + _u32(GGUF_TYPE_ARRAY) + _u32(GGUF_TYPE_UINT64) + _u64(len(offsets))
        + b"".join(_u64(o) for o in offsets),
        _gguf_str("audiocpp.embedded_files.data") + _u32(GGUF_TYPE_ARRAY) + _u32(GGUF_TYPE_UINT8) + _u64(len(file_blob))
        + file_blob,
    ]

    infos = []
    blobs = []
    offset = 0
    for name, shape, ggml_type, data in tensors:
        dims_rev = b"".join(_u64(d) for d in reversed(shape))
        infos.append(_gguf_str(name) + _u32(len(shape)) + dims_rev + _u32(ggml_type) + _u64(offset))
        padded_len = _pad32(len(data))
        blobs.append(data + b"\x00" * (padded_len - len(data)))
        offset += padded_len

    header = bytearray()
    header.extend(_u32(GGUF_MAGIC))
    header.extend(_u32(GGUF_VERSION))
    header.extend(_u64(len(tensors)))
    header.extend(_u64(len(kvs)))
    for kv in kvs:
        header.extend(kv)
    for info in infos:
        header.extend(info)

    pad_header = _pad32(len(header)) - len(header)
    header.extend(b"\x00" * pad_header)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        f.write(header)
        for blob in blobs:
            f.write(blob)

    size_mb = output.stat().st_size / (1024 * 1024)
    print(f"Wrote {output} ({size_mb:.2f} MB): {len(tensors)} tensors ({quantized_count} Q8_0), {len(file_names)} embedded files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--phonemizer", type=Path, default=Path("weights/phonemizer"))
    parser.add_argument("--tables", type=Path, default=None, help="Path to dizione *.txt tables (auto-detected if omitted)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--float32", action="store_true", help="Keep all tensors float32 instead of Q8_0 block quantization")
    args = parser.parse_args()
    export_gguf(args.checkpoint, args.phonemizer, find_dizione_tables(args.tables), args.output, quantize=not args.float32)


if __name__ == "__main__":
    main()
