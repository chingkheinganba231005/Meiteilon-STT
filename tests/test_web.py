"""The browser decoder against the Python one, and the compact language-model file against NGram."""
import gzip
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from meiteilon_stt.decode import BeamDecoder, greedy
from meiteilon_stt.lm import EOS, NGram
from meiteilon_stt.vocab import INDEX, TOKENS
from meiteilon_stt.web_lm import build

LINES = ["ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯤ", "ꯑꯩ ꯆꯥꯛ ꯆꯥꯕ ꯄꯥꯝꯃꯤ", "ꯅꯍꯥꯛ ꯆꯥꯛ ꯆꯥꯔꯤ", "ꯑꯩ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ", "ꯃꯍꯥꯛ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ"] * 3
HERE = Path(__file__).parent


def noisy_path(text: str, seed: int) -> np.ndarray:
    """Frames that spell `text` with some doubt, as log-probabilities (frames, 57)."""
    rng = np.random.default_rng(seed)
    frames = []
    for c in text:
        for k in (INDEX[c], 0):
            p = np.full(len(TOKENS), 1e-3) + 0.05 * rng.random(len(TOKENS))
            p[k] += 1.0 if rng.random() > 0.2 else 0.15
            frames.append(np.log(p / p.sum()))
    return np.array(frames, dtype=np.float32)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_code_matches_python(tmp_path):
    lm = NGram.train(LINES, order=5, unit="char")
    data = build(lm)
    (tmp_path / "lm.bin.gz").write_bytes(data)
    assert len(data) < 200_000
    logp = [[h, w, lm.logp(tuple(h), w)] for h in ("", "ꯑ", "ꯑꯩ ", "ꯑꯩ ꯆꯥ", "ꯃꯍꯥꯛ ꯂꯥꯏꯔ", "ꯆꯥꯛ ꯆꯥꯔꯤ", "ꯊ")
            for w in ("ꯑ", "ꯩ", " ", "ꯆ", "ꯥ", "ꯛ", "ꯔ", "ꯤ", "ꯕ", "ꯊ", EOS)]
    cfg = {"alpha": 0.35, "beta": 0.0, "beam": 8}
    dec = BeamDecoder(lm, **cfg)
    clips = []
    for i, t in enumerate(["ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯤ", "ꯃꯍꯥꯛ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ", "ꯅꯍꯥꯛ ꯆꯥꯛ ꯆꯥꯕ", "ꯑꯩ ꯄꯥꯝꯃꯤ ꯂꯥꯏ"]):
        lp = noisy_path(t, i)
        clips.append({"frames": len(lp), "lp": lp.ravel().tolist(), "greedy": greedy(lp), "beam": dec(lp)})
    (tmp_path / "fixture.json").write_text(json.dumps({"logp": logp, "decoder": cfg, "clips": clips}), encoding="utf-8")
    r = subprocess.run(["node", str(HERE / "web_parity.mjs"), str(tmp_path / "lm.bin.gz"), str(tmp_path / "fixture.json")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout


def test_compact_file_is_gzip_with_magic():
    data = build(NGram.train(LINES, order=3, unit="char"))
    assert gzip.decompress(data)[:4] == b"MLM1"
