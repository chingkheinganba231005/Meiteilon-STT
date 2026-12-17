"""Export the recognizer for the browser: one int8 ONNX file, the language model and a manifest.

    python -m meiteilon_stt.web_export --checkpoint run/best.pt --decoder run/decode/decoder.json --out web_model

Writes to --out:
  model.int8.onnx   (1, samples) normalized 16 kHz audio -> (1, frames, 57) log-probabilities; the
                    matrix multiplications hold int8 weights, the rest stays float32
  lm.bin.gz         the character language model in the form `web_lm` writes (when the decoder uses one)
  meta.json         file sizes and SHA-256 sums, the output alphabet, the decoder weights

The graph takes one clip with no padding mask, so the page decodes clips one at a time. Convolutions
stay in float32 because ONNX Runtime Web has no integer convolution kernel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from torch import nn

from .vocab import TOKENS

SAMPLES_PER_FRAME = 320        # 16 kHz audio, 50 frames per second


class Graph(nn.Module):
    """Normalized audio in, log-probabilities out (what `Recognizer.log_probs` computes for one clip)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        return torch.log_softmax(self.model(input_values=audio[:, None, :]).logits, -1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def export_fp32(checkpoint: str | Path, path: Path, opset: int = 17) -> None:
    from .model import load
    model, _ = load(checkpoint)
    x = torch.randn(1, 16000 * 4)
    with torch.no_grad():
        torch.onnx.export(Graph(model).eval(), (x,), str(path), input_names=["audio"], output_names=["logp"],
                          dynamic_axes={"audio": {1: "samples"}, "logp": {1: "frames"}},
                          opset_version=opset, dynamo=False)


def quantize(src: Path, dst: Path) -> None:
    """Dynamic int8 for MatMul weights, one scale per output channel (closer to float32 than one per
    matrix); the result is a single file (it must stay under 2 GB)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    tmp = dst.with_suffix(".tmp.onnx")
    quantize_dynamic(str(src), str(tmp), op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8,
                     per_channel=True, use_external_data_format=True)
    m = onnx.load(str(tmp), load_external_data=True)
    onnx.save_model(m, str(dst), save_as_external_data=False)
    for p in tmp.parent.glob(tmp.name + "*"):
        p.unlink()
    for p in tmp.parent.glob(tmp.stem + "*.data"):
        p.unlink()
    if dst.stat().st_size >= 2**31:
        raise RuntimeError("the int8 graph is larger than 2 GB: the browser cannot load it")


def export(checkpoint: str | Path, out: Path, decoder: str | Path | None = None, keep_fp32: bool = False) -> dict:
    """Write model.int8.onnx, lm.bin.gz (if the decoder uses a language model) and meta.json to `out`;
    returns the manifest. `checkpoint` is anything `meiteilon_stt.model.load` reads."""
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as td:
        fp32 = Path(td) / "model.fp32.onnx"
        export_fp32(checkpoint, fp32)
        quantize(fp32, out / "model.int8.onnx")
        if keep_fp32:
            fp32.replace(out / "model.fp32.onnx")
    files = ["model.int8.onnx"]
    dec = {"lm": None}
    if decoder:
        cfg = json.loads(Path(decoder).read_text())
        if cfg.get("lm"):
            from .lm import NGram
            from .web_lm import build
            lm = NGram.load(Path(decoder).parent / cfg["lm"])
            (out / "lm.bin.gz").write_bytes(build(lm))
            files.append("lm.bin.gz")
            dec = {"lm": "lm.bin.gz", "alpha": cfg["alpha"], "beta": cfg["beta"], "beam": cfg.get("beam", 32)}
    meta = {"tokens": TOKENS, "sample_rate": 16000, "samples_per_frame": SAMPLES_PER_FRAME,
            "decoder": dec,
            "files": {f: {"bytes": (out / f).stat().st_size, "sha256": sha256(out / f)} for f in files}}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--decoder", default=None, help="decoder.json written by `tune`")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep_fp32", action="store_true", help="also leave the float32 graph in --out")
    a = ap.parse_args()
    meta = export(a.checkpoint, Path(a.out), a.decoder, a.keep_fp32)
    for f, info in meta["files"].items():
        print(f"{f}: {info['bytes'] / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
