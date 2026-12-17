"""MeiteiLon STT inference: audio in, Meitei Mayek text out.

    from meiteilon_stt.recognize import Recognizer
    asr = Recognizer("best.pt", decoder="decoder.json")      # decoder.json: from meiteilon_stt.tune (optional)
    asr.transcribe_batch([(wav, 16000), ...])

Or from the published model (downloads it once; weights, language model and decoder settings come along):

    asr = Recognizer.from_pretrained("Chingkheinganba/meiteilon-stt")

Without a decoder file it decodes greedily. With one, it runs the beam search with the language model
and weights chosen on dev data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .data.dataset import normalize_wave, resample
from .decode import BeamDecoder, greedy


class Recognizer:
    def __init__(self, checkpoint: str | Path, decoder: str | Path | None = None, device: str | None = None,
                 threads: int | None = None, max_seconds: float = 240.0):
        from .model import load
        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.meta = load(checkpoint, device=str(self.device))
        self.max_seconds = max_seconds
        self.decoder = None
        if decoder:
            self.decoder = load_decoder(decoder)

    @classmethod
    def from_pretrained(cls, repo: str | Path, revision: str | None = None, **kwargs) -> "Recognizer":
        """A folder in the Hugging Face layout, or a Hub repo id (the ONNX files are not downloaded)."""
        path = Path(repo)
        if not path.is_dir():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(str(repo), revision=revision, allow_patterns=[
                "config.json", "model.safetensors", "meiteilon_stt.json", "decoder.json", "lm_*.pkl.gz"]))
        return cls(path, decoder=path / "decoder.json" if (path / "decoder.json").exists() else None, **kwargs)

    @torch.no_grad()
    def log_probs(self, items: list[tuple[np.ndarray, int]]) -> list[np.ndarray]:
        """(frames, 57) log-probabilities per clip, computed in batches of similar length."""
        wavs = [normalize_wave(resample(np.asarray(w, dtype=np.float32), sr)) for w, sr in items]
        order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
        out: list[np.ndarray | None] = [None] * len(wavs)
        amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        i = 0
        while i < len(order):
            j, longest = i, 0
            while j < len(order) and max(longest, len(wavs[order[j]])) * (j - i + 1) <= self.max_seconds * 16000 or j == i:
                longest = max(longest, len(wavs[order[j]]))
                j += 1
            idx = order[i:j]
            x = torch.zeros(len(idx), longest)
            mask = torch.zeros(len(idx), longest, dtype=torch.int32)
            for k, n in enumerate(idx):
                x[k, :len(wavs[n])] = torch.from_numpy(wavs[n])
                mask[k, :len(wavs[n])] = 1
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                lg = self.model(input_values=x[:, None].to(self.device), padding_mask=mask.to(self.device)).logits
            lp = torch.log_softmax(lg.float(), -1)
            lens = self.model.model.audio_tower._get_output_attention_mask(mask.to(self.device), target_length=lp.shape[1]).sum(-1)
            for k, n in enumerate(idx):
                out[n] = lp[k, :int(lens[k])].cpu().numpy()
            i = j
        return out

    def decode(self, lp: np.ndarray) -> str:
        return self.decoder(lp) if self.decoder is not None else greedy(lp)

    def transcribe_batch(self, items: list[tuple[np.ndarray, int]]) -> list[str]:
        return [self.decode(lp) for lp in self.log_probs(items)]


def load_decoder(path: str | Path) -> BeamDecoder | None:
    """A beam decoder from a decoder.json written by `meiteilon_stt.tune` (None if it chose greedy)."""
    from .lm import NGram
    path = Path(path)
    cfg = json.loads(path.read_text())
    if cfg.get("lm") is None:
        return None
    lm = NGram.load(path.parent / cfg["lm"])
    return BeamDecoder(lm, alpha=cfg["alpha"], beta=cfg["beta"], beam=cfg.get("beam", 32))
