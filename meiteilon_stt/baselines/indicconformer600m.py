"""AI4Bharat IndicConformer 600M multilingual (MIT), the Manipuri slice: the int8 sherpa-onnx export by
Docglasses-AI, where the shared 22-language CTC head is masked to Manipuri's 256 tokens. Greedy CTC
on a CPU. The original NeMo checkpoint (`ai4bharat/indic-conformer-600m-multilingual`) is gated."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .indicconformer import RATE, resample

REPO = "Docglasses-AI/indic-conformer-600m-sherpa-onnx-int8"
FILES = ("indicconformer-mni.int8.onnx", "indicconformer-tokens.txt")


def download(repo: str = REPO) -> Path:
    from huggingface_hub import hf_hub_download
    folder = Path(os.environ.get("MEITEILON_STT_CACHE", Path.home() / ".cache" / "meiteilon_stt")) / "indicconformer-600m"
    for f in FILES:
        hf_hub_download(repo, f, local_dir=folder)
    return folder


class IndicConformer600M:
    def __init__(self, source: str = REPO, threads: int | None = None):
        import sherpa_onnx
        folder = Path(source) if Path(source).is_dir() else download(source)
        self.rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(folder / FILES[0]), tokens=str(folder / FILES[1]),
            num_threads=threads or 4, decoding_method="greedy_search")

    def transcribe_batch(self, items: list[tuple[np.ndarray, int]]) -> list[str]:
        streams = []
        for w, sr in items:
            s = self.rec.create_stream()
            s.accept_waveform(RATE, resample(w, sr))
            streams.append(s)
        self.rec.decode_streams(streams)
        return [s.result.text.strip() for s in streams]
