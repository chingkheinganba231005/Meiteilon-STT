"""Training data: clips from packed corpora, batched by total audio length, with light augmentation.

* `PackedCorpus` reads one clip by offset from `audio.bin` (see `meiteilon_stt.data.pack`).
* `split_dev` holds out a fixed set of training clips (chosen by a hash of the clip id, so the same
  clips on every machine and every resume) to pick the best checkpoint; the IndicVoices valid split
  is kept for the final test only.
* `LengthBatches` groups clips of similar length so little of a batch is padding, caps each batch at
  `max_seconds` of audio, and shuffles the batches; one pass over it is one epoch.
* `collate` decodes, applies speed perturbation (0.9x / 1.0x / 1.1x, as in Kaldi recipes) and gain,
  and normalizes each clip to zero mean and unit variance, which is what the w2v2-style encoder expects.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
from math import gcd
from pathlib import Path

import numpy as np

from ..vocab import encode

RATE = 16000


def load_items(pack_dir: str | Path) -> list[dict]:
    pack_dir = Path(pack_dir)
    items = [json.loads(ln) for ln in (pack_dir / "items.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for it in items:
        it["pack"] = str(pack_dir)
    return items


def in_dev(item_id: str, per_mille: int) -> bool:
    return int(hashlib.md5(item_id.encode()).hexdigest()[:8], 16) % 1000 < per_mille


def split_dev(items: list[dict], per_mille: int = 3) -> tuple[list[dict], list[dict]]:
    train = [it for it in items if not in_dev(it["id"], per_mille)]
    dev = [it for it in items if in_dev(it["id"], per_mille)]
    return train, dev


def resample(wav: np.ndarray, sr: int, target: int = RATE) -> np.ndarray:
    if sr == target:
        return wav.astype(np.float32, copy=False)
    from scipy.signal import resample_poly
    g = gcd(sr, target)
    return resample_poly(wav, target // g, sr // g).astype(np.float32)


class PackedCorpus:
    """Random access to the clips of one or more packs."""

    def __init__(self):
        self._fh: dict[str, object] = {}

    def read(self, item: dict) -> np.ndarray:
        import soundfile as sf
        path = Path(item["pack"]) / "audio.bin"
        fh = self._fh.get(str(path))
        if fh is None:                       # one handle per pack and per worker process
            fh = self._fh[str(path)] = open(path, "rb")
        fh.seek(item["offset"])
        wav, sr = sf.read(io.BytesIO(fh.read(item["nbytes"])), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return resample(wav, sr)


class LengthBatches:
    """Batches of clips of similar duration, at most `max_seconds` of audio each, in random order.
    `epoch` seeds the shuffle, so a resumed run sees the same batches."""

    def __init__(self, items: list[dict], max_seconds: float, seed: int = 0, bucket: int = 2000):
        self.items, self.max_seconds, self.seed, self.bucket = items, max_seconds, seed, bucket

    def batches(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed * 100003 + epoch)
        order = list(range(len(self.items)))
        rng.shuffle(order)
        out = []
        for s in range(0, len(order), self.bucket):          # sort within large random chunks
            chunk = sorted(order[s:s + self.bucket], key=lambda i: self.items[i]["duration"])
            batch, longest = [], 0.0
            for i in chunk:
                d = self.items[i]["duration"] * 1.1           # room for 0.9x speed
                if batch and max(longest, d) * (len(batch) + 1) > self.max_seconds:
                    out.append(batch)
                    batch, longest = [], 0.0
                batch.append(i)
                longest = max(longest, d)
            if batch:
                out.append(batch)
        rng.shuffle(out)
        return out


def speed(wav: np.ndarray, factor: float) -> np.ndarray:
    """Speed perturbation by resampling: changes tempo and pitch together, like `sox speed`."""
    if factor == 1.0:
        return wav
    from scipy.signal import resample_poly
    up, down = {0.9: (10, 9), 1.1: (10, 11)}[factor]
    return resample_poly(wav, up, down).astype(np.float32)


def normalize_wave(wav: np.ndarray) -> np.ndarray:
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype(np.float32)


class Collate:
    def __init__(self, corpus: PackedCorpus | None = None, augment: bool = False, seed: int = 0):
        self.corpus, self.augment, self.rng = corpus or PackedCorpus(), augment, random.Random(seed)

    def __call__(self, items: list[dict]) -> dict:
        import torch
        wavs, labels = [], []
        for it in items:
            w = self.corpus.read(it)
            if self.augment:
                w = speed(w, self.rng.choice((0.9, 1.0, 1.0, 1.1)))
                w = w * 10 ** (self.rng.uniform(-6, 6) / 20)
            wavs.append(normalize_wave(w))
            labels.append(encode(it["target"]))
        n = max(len(w) for w in wavs)
        x = torch.zeros(len(wavs), n)
        mask = torch.zeros(len(wavs), n, dtype=torch.bool)
        for i, w in enumerate(wavs):
            x[i, :len(w)] = torch.from_numpy(w)
            mask[i, :len(w)] = True
        L = max(1, max(len(l) for l in labels))
        y = torch.full((len(labels), L), -100, dtype=torch.long)
        for i, l in enumerate(labels):
            y[i, :len(l)] = torch.tensor(l, dtype=torch.long)
        return {"input_values": x, "padding_mask": mask, "labels": y, "ids": [it["id"] for it in items]}
