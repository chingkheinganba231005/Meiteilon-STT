"""AI4Bharat IndicConformer for Manipuri (hybrid CTC/RNNT, large; MIT), in the ONNX export by
OpenVoiceOS, decoded greedily with CTC through `onnx-asr`. Runs on a CPU. The original NeMo model
(`ai4bharat/indicconformer_stt_mni_hybrid_ctc_rnnt_large`) is gated."""
from __future__ import annotations

import os
from math import gcd
from pathlib import Path

import numpy as np

REPO = "OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-mni-onnx"
RATE = 16000


def resample(wav: np.ndarray, sr: int, target: int = RATE) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if sr != target:
        from scipy.signal import resample_poly
        g = gcd(sr, target)
        wav = resample_poly(wav, target // g, sr // g).astype(np.float32)
    return wav


def download(repo: str = REPO) -> Path:
    """A plain folder: ONNX Runtime refuses external weights behind the Hugging Face cache's symlinks."""
    from huggingface_hub import snapshot_download
    folder = Path(os.environ.get("MEITEILON_STT_CACHE", Path.home() / ".cache" / "meiteilon_stt")) / repo.replace("/", "--")
    snapshot_download(repo, local_dir=folder, allow_patterns=["config.json", "vocab.txt", "model.onnx", "model.onnx_data"])
    return folder


class IndicConformer:
    def __init__(self, source: str = REPO, threads: int | None = None):
        import onnx_asr
        kw = {}
        if threads:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
            kw["sess_options"] = so
        folder = Path(source) if Path(source).is_dir() else download(source)
        self.model = onnx_asr.load_model("nemo-conformer-ctc", folder, **kw)

    def transcribe_batch(self, items: list[tuple[np.ndarray, int]]) -> list[str]:
        wavs = [resample(w, sr) for w, sr in items]
        out = self.model.recognize(wavs, sample_rate=RATE)
        return [o if isinstance(o, str) else getattr(o, "text", str(o)) for o in out]
