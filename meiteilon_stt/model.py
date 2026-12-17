"""The recognizer: Meta's Omnilingual ASR CTC encoder (Apache-2.0), fine-tuned with a Meitei Mayek head.

Why this encoder: it was pre-trained on 4.3 million hours in 1,600+ languages and fine-tuned for
recognition in all of them, Manipuri included, so it already hears Manipuri: run as released, it
writes Manipuri speech correctly but in Latin or Bengali letters, since its 10,288 characters hold no
Meitei Mayek. The paper behind it recommends starting language-specific fine-tuning from its CTC
models rather than from the self-supervised ones.

What changes: the 10,288-way CTC head becomes a 57-way head over `meiteilon_stt.vocab.TOKENS`. Each new
row starts from the old row of the letter the model already uses for that sound (ꯀ from ক, ꯃ from ম,
and so on, see `SEED`), blank from blank and space from space, so the first steps start from what the
model knows instead of from noise.

Fine-tuning adds a SpecAugment-style time mask (spans of frames set to zero, on the encoder input),
which the model's own configuration has no option for.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .vocab import BLANK, SPACE, TOKENS

INFO = "meiteilon_stt.json"     # next to config.json in a Hugging Face folder

BASES = {"300m": "hf-audio/omniasr-ctc-300m-v2", "1b": "hf-audio/omniasr-ctc-1b-v2",
         "3b": "hf-audio/omniasr-ctc-3b-v2", "7b": "hf-audio/omniasr-ctc-7b-v2"}

# Meitei Mayek letter -> characters of the old vocabulary for the same sound (the first one found is used)
SEED = {
    "ꯀ": "কk", "ꯁ": "সs", "ꯂ": "লl", "ꯃ": "মm", "ꯄ": "পp", "ꯅ": "নn", "ꯆ": "চc", "ꯇ": "তt", "ꯈ": "খ",
    "ꯉ": "ঙ", "ꯊ": "থ", "ꯋ": "ৱw", "ꯌ": "য়y", "ꯍ": "হh", "ꯎ": "উu", "ꯏ": "ইi", "ꯐ": "ফf", "ꯑ": "অa",
    "ꯒ": "গg", "ꯓ": "ঝ", "ꯔ": "রr", "ꯕ": "বb", "ꯖ": "জj", "ꯗ": "দd", "ꯘ": "ঘ", "ꯙ": "ধ", "ꯚ": "ভv",
    "ꯛ": "ক", "ꯜ": "ল", "ꯝ": "ম", "ꯞ": "প", "ꯟ": "ন", "ꯠ": "ৎত", "ꯡ": "ঙং", "ꯢ": "ই",
    "ꯣ": "োo", "ꯤ": "িi", "ꯥ": "াa", "ꯦ": "েe", "ꯧ": "ৌ", "ꯨ": "ুu", "ꯩ": "ৈ", "ꯪ": "ং", "꯭": "্",
    "꯰": "০0", "꯱": "১1", "꯲": "২2", "꯳": "৩3", "꯴": "৪4", "꯵": "৫5", "꯶": "৬6", "꯷": "৭7", "꯸": "৮8", "꯹": "৯9",
}


def seed_rows(old_vocab: dict[str, int], blank_id: int) -> list[int | None]:
    """For each new token, the old head row to copy (None: start from the mean row)."""
    rows = []
    for t in TOKENS:
        if t == BLANK:
            rows.append(blank_id)
        elif t == SPACE:
            rows.append(old_vocab.get(" "))
        else:
            rows.append(next((old_vocab[c] for c in SEED.get(t, "") if c in old_vocab), None))
    return rows


class TimeMask:
    """Zero random spans of encoder-input frames while training (SpecAugment time masking)."""

    def __init__(self, prob: float = 0.05, span: int = 10):
        self.prob, self.span = prob, span

    def __call__(self, module, args, output):
        if not module.training or self.prob <= 0:
            return output
        x = output
        B, T, _ = x.shape
        n = int(self.prob * T / self.span + torch.rand(()).item())
        if n == 0 or T <= self.span:
            return output
        starts = torch.randint(0, T - self.span, (B, n), device=x.device)
        idx = (starts[..., None] + torch.arange(self.span, device=x.device)).reshape(B, -1)
        keep = torch.ones(B, T, dtype=torch.bool, device=x.device)
        keep.scatter_(1, idx, False)
        return x * keep[..., None].to(x.dtype)


def build(base: str = "1b", time_mask: float = 0.05, layerdrop: float | None = None, dtype=torch.float32):
    """A base Omnilingual CTC model with its head replaced by the Meitei Mayek head."""
    from transformers import AutoModelForCTC, AutoTokenizer
    repo = BASES.get(base, base)
    model = AutoModelForCTC.from_pretrained(repo, dtype=dtype)
    old_vocab = AutoTokenizer.from_pretrained(repo).get_vocab()
    old = model.ctc_head
    head = nn.Linear(old.in_features, len(TOKENS), dtype=old.weight.dtype)
    with torch.no_grad():
        mean_w, mean_b = old.weight.mean(0), old.bias.mean(0)
        for i, r in enumerate(seed_rows(old_vocab, model.config.blank_token_id)):
            head.weight[i] = old.weight[r] if r is not None else mean_w
            head.bias[i] = old.bias[r] if r is not None else mean_b
    model.ctc_head = head
    model.config.vocab_size = len(TOKENS)
    model.config.blank_token_id = 0
    model.config.pad_token_id = 0
    model.config.ctc_zero_infinity = True
    if layerdrop is not None:
        model.model.audio_tower.layerdrop = layerdrop
    model.model.audio_tower.subsampling.register_forward_hook(TimeMask(time_mask))
    return model


def freeze_subsampling(model) -> None:
    """The convolutional front end stays as pre-trained (as in every wav2vec 2.0 fine-tuning recipe)."""
    for p in model.model.audio_tower.subsampling.parameters():
        p.requires_grad = False


def save(model, path: str | Path, meta: dict | None = None, half: bool = False) -> None:
    sd = {k: (v.to(torch.bfloat16) if half and v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "config": model.config.to_dict(), "meta": meta or {}}, path)


def save_pretrained(model, folder: str | Path, meta: dict | None = None) -> None:
    """The Hugging Face layout: config.json, model.safetensors (float16) and meiteilon_stt.json (the
    output alphabet and anything in `meta`). Read back with `load` or `Recognizer.from_pretrained`."""
    import json
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    half = {k: v.to(torch.float16) if v.is_floating_point() else v for k, v in model.state_dict().items()}
    bad = [k for k, v in half.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if bad:
        raise ValueError(f"float16 cannot hold these weights ({bad[:3]}...)")
    model.save_pretrained(folder, state_dict=half, safe_serialization=True)
    (folder / INFO).write_text(json.dumps({"tokens": TOKENS, **(meta or {})}, ensure_ascii=False, indent=1),
                               encoding="utf-8")


def load(path: str | Path, device: str = "cpu", dtype=torch.float32):
    """A fine-tuned model ready for inference: from a checkpoint written by `save`, or from a folder in
    the Hugging Face layout written by `save_pretrained`. Returns (model, meta)."""
    from transformers import AutoConfig, AutoModelForCTC
    path = Path(path)
    if path.is_dir():
        import json
        info = json.loads((path / INFO).read_text(encoding="utf-8"))
        if info.get("tokens") != TOKENS:
            raise ValueError(f"{path}: the output alphabet differs from this version of meiteilon_stt")
        model = AutoModelForCTC.from_pretrained(path, dtype=dtype)
        return model.to(device).eval(), info
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    config = AutoConfig.for_model(cfg.pop("model_type"), **cfg)
    model = AutoModelForCTC.from_config(config)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    return model.to(device=device, dtype=dtype).eval(), ck.get("meta", {})
