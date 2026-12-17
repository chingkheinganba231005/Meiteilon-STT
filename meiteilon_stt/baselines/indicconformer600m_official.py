"""AI4Bharat IndicConformer 600M multilingual (MIT), the official release
(`ai4bharat/indic-conformer-600m-multilingual`, gated: accept its terms on Hugging Face). Its ONNX encoder
runs once per clip; then both of its decoders on the Manipuri vocabulary, the CTC head (greedy, masked to
Manipuri's tokens) and the RNN-T (greedy, Manipuri's joint output). This follows the model's own
`model_onnx.py`, on a CPU."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .indicconformer import resample

REPO = "ai4bharat/indic-conformer-600m-multilingual"
LANG = "mni"
BLANK = 256            # the blank within one language's 257 outputs
SOS = 256
MAX_SYMBOLS = 10       # RNN-T symbols per encoder frame
PRED_LAYERS, PRED_HIDDEN = 2, 640


def download(repo: str = REPO) -> Path:
    """To a plain folder: ONNX Runtime refuses external weights behind the Hugging Face cache's links."""
    from huggingface_hub import hf_hub_download, snapshot_download
    folder = Path(os.environ.get("MEITEILON_STT_CACHE", Path.home() / ".cache" / "meiteilon_stt")) / \
        "indic-conformer-600m-official"
    snapshot_download(repo, local_dir=folder, ignore_patterns=["assets/joint_post_net_*", "*.py"])
    hf_hub_download(repo, f"assets/joint_post_net_{LANG}.onnx", local_dir=folder)
    return folder


class IndicConformer600MOfficial:
    def __init__(self, source: str = REPO, threads: int | None = None):
        import onnxruntime as ort
        import torch
        folder = Path(source) if Path(source).is_dir() else download(source)
        a = folder / "assets"
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        sess = lambda name: ort.InferenceSession(str(a / f"{name}.onnx"), opts,  # noqa: E731
                                                 providers=["CPUExecutionProvider"])
        self.torch = torch
        self.pre = torch.jit.load(str(a / "preprocessor.ts"), map_location="cpu")
        self.encoder, self.ctc = sess("encoder"), sess("ctc_decoder")
        self.joint_enc, self.joint_pred, self.joint_pre = sess("joint_enc"), sess("joint_pred"), sess("joint_pre_net")
        self.joint_post, self.pred = sess(f"joint_post_net_{LANG}"), sess("rnnt_decoder")
        self.vocab = json.loads((a / "vocab.json").read_text(encoding="utf-8"))[LANG]
        self.mask = np.array(json.loads((a / "language_masks.json").read_text(encoding="utf-8"))[LANG])

    def _text(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids).replace("▁", " ").strip()

    def encode(self, wav: np.ndarray):
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None]
        with torch.inference_mode():
            feats, length = self.pre(input_signal=x, length=torch.tensor([x.shape[-1]]))
        return self.encoder.run(["outputs", "encoded_lengths"],
                                {"audio_signal": feats.numpy(), "length": length.numpy()})

    def ctc_decode(self, enc: np.ndarray) -> str:
        logits = self.ctc.run(["logprobs"], {"encoder_output": enc})[0][0][:, self.mask]
        path = logits.argmax(-1)
        keep = np.r_[True, path[1:] != path[:-1]] & (path != BLANK)
        return self._text(path[keep].tolist())

    def rnnt_decode(self, enc: np.ndarray) -> str:
        f_all = self.joint_enc.run(["output"], {"input": enc.transpose(0, 2, 1)})[0]       # 1 x T x H
        hyp = [SOS]
        state = (np.zeros((PRED_LAYERS, 1, PRED_HIDDEN), np.float32), np.zeros((PRED_LAYERS, 1, PRED_HIDDEN), np.float32))
        g = None
        for t in range(f_all.shape[1]):
            f = f_all[:, t:t + 1, :]
            for _ in range(MAX_SYMBOLS):
                if g is None:    # prediction network output for the last emitted symbol
                    out, _, s0, s1 = self.pred.run(["outputs", "prednet_lengths", "states", "162"],
                                                   {"targets": np.array([[hyp[-1]]], np.int32),
                                                    "target_length": np.array([1], np.int32),
                                                    "states.1": state[0], "onnx::Slice_3": state[1]})
                    g = (self.joint_pred.run(["output"], {"input": out.transpose(0, 2, 1)})[0], (s0, s1))
                joint = self.joint_pre.run(["output"], {"input": f + g[0]})[0]
                tok = int(self.joint_post.run(["output"], {"input": joint})[0].argmax(-1).ravel()[0])
                if tok == BLANK:
                    break
                hyp.append(tok)
                state, g = g[1], None
        return self._text(hyp[1:])

    def transcribe_batch(self, items: list[tuple[np.ndarray, int]]) -> list[dict]:
        rows = []
        for w, sr in items:
            enc, _ = self.encode(resample(w, sr))
            rows.append({"hyp": self.ctc_decode(enc), "hyp_rnnt": self.rnnt_decode(enc)})
        return rows
