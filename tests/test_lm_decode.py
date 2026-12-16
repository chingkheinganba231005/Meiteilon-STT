import math

import numpy as np
import pytest

from meiteilon_stt.decode import BeamDecoder, greedy
from meiteilon_stt.lm import EOS, NGram
from meiteilon_stt.vocab import INDEX, TOKENS, decode_ids, encode, target

LINES = ["ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯤ", "ꯑꯩ ꯆꯥꯛ ꯆꯥꯕ ꯄꯥꯝꯃꯤ", "ꯅꯍꯥꯛ ꯆꯥꯛ ꯆꯥꯔꯤ", "ꯑꯩ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ", "ꯃꯍꯥꯛ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ"] * 3


@pytest.mark.parametrize("unit,order", [("word", 1), ("word", 2), ("word", 3), ("char", 4)])
def test_kneser_ney_distributions_sum_to_one(unit, order):
    lm = NGram.train(LINES, order=order, unit=unit)
    vocab = sorted({u for g in lm.counts[1] for u in g})
    for hist in [(), tuple(LINES[0].split()[:1]), ("ꯑꯩ", "ꯆꯥꯛ"), ("ꯊꯧ",)] if unit == "word" else [(), ("ꯑ",), ("ꯑ", "ꯩ", " ")]:
        total = sum(math.exp(lm.logp(hist, w)) for w in vocab)
        total += math.exp(lm.logp(hist, "never-seen"))        # the share of one unseen unit
        assert total == pytest.approx(1.0, abs=1e-6)


def test_lm_prefers_seen_sentences(tmp_path):
    lm = NGram.train(LINES, order=3, unit="word")
    assert lm.sentence_logp("ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯤ") > lm.sentence_logp("ꯆꯥꯔꯤ ꯆꯥꯛ ꯑꯩ")
    lm.save(tmp_path / "lm.pkl.gz")
    lm2 = NGram.load(tmp_path / "lm.pkl.gz")
    assert lm2.logp(("ꯑꯩ",), "ꯆꯥꯛ") == pytest.approx(lm.logp(("ꯑꯩ",), "ꯆꯥꯛ"))
    assert lm.perplexity(LINES[:2]) < lm.perplexity(["ꯄꯥꯔꯤ ꯑꯩ"])


def test_vocab_round_trip():
    t = target("<noise> ꯑꯩꯒꯤ ꯃꯤꯡ ꯫")
    assert t == "ꯑꯩꯒꯤ ꯃꯤꯡ"
    assert target("hello ꯑꯩ") is None
    ids = encode(t)
    seq = []
    for i in ids:                       # CTC path with blanks and repeats
        seq += [i, i, 0]
    assert decode_ids(seq) == t
    assert len(TOKENS) == 57 and TOKENS[0] == "<blank>"


def path_log_probs(text: str, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Frames that spell `text` (one character, then a blank), as log-probabilities."""
    rng = np.random.default_rng(seed)
    frames = []
    for c in text:
        for k in (INDEX[c], 0):
            p = np.full(len(TOKENS), 1e-4)
            p[k] = 1.0
            p += noise * rng.random(len(TOKENS))
            frames.append(np.log(p / p.sum()))
    return np.array(frames, dtype=np.float32)


def test_beam_without_lm_equals_greedy_on_clear_input():
    lp = path_log_probs("ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯤ", noise=0.01)
    assert BeamDecoder(None, beam=8)(lp) == greedy(lp) == "ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯤ"


@pytest.mark.parametrize("unit,order", [("word", 3), ("char", 6)])
def test_lm_fixes_an_ambiguous_character(unit, order):
    lm = NGram.train(LINES, order=order, unit=unit)
    lp = path_log_probs("ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯤ")
    # make the last-but-one letter ambiguous: ꯔ slightly less likely than ꯕ
    i = 2 * (len("ꯑꯩ ꯆꯥꯛ ꯆꯥ"))
    p = np.full(len(TOKENS), 1e-4)
    p[INDEX["ꯕ"]], p[INDEX["ꯔ"]] = 0.55, 0.45
    lp[i] = np.log(p / p.sum())
    assert greedy(lp) == "ꯑꯩ ꯆꯥꯛ ꯆꯥꯕꯤ"
    assert BeamDecoder(lm, alpha=1.0, beta=0.0, beam=16)(lp) == "ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯤ"


def test_repeated_letters_need_a_blank():
    # ꯃ ꯃ without a blank between is one ꯃ; with a blank, two
    one = [INDEX["ꯑ"], INDEX["ꯝ"], INDEX["ꯝ"], 0]
    two = [INDEX["ꯑ"], INDEX["ꯝ"], 0, INDEX["ꯝ"], 0]
    for ids, want in [(one, "ꯑꯝ"), (two, "ꯑꯝꯝ")]:
        lp = np.log(np.eye(len(TOKENS))[ids] * 0.999 + 1e-5).astype(np.float32)
        assert BeamDecoder(None, beam=4)(lp) == want == greedy(lp)


def test_word_lm_does_not_glue_words_together():
    # junk mass on other letters tempted the search to skip spaces and never finish a word
    lm = NGram.train(LINES, order=3, unit="word")
    rng = np.random.default_rng(0)
    text = "ꯑꯩ ꯆꯥꯛ ꯆꯥꯕ ꯄꯥꯝꯃꯤ"
    frames = []
    for c in text:
        for k in (INDEX[c], 0, 0):
            p = rng.dirichlet(np.ones(len(TOKENS)) * 0.05) * 0.3
            p[k] += 0.7
            frames.append(np.log(p + 1e-8))
    lp = np.array(frames, dtype=np.float32)
    assert BeamDecoder(lm, alpha=2.0, beta=0.0, beam=16)(lp) == text
    # the same search without the partial-word penalty fails here
    assert BeamDecoder(lm, alpha=2.0, beta=0.0, beam=16, unk_offset=0.0)(lp) != text
