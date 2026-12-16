"""CTC decoding: greedy, or prefix beam search with an n-gram language model (shallow fusion).

The score of a hypothesis is   log P_ctc(text | audio) + alpha * log P_lm(text) + beta * (number of units),
the usual one-pass recipe (Hannun et al. 2014): `alpha` weighs the language model and `beta` makes up
for its bias towards short outputs. Both are chosen on dev data (`tune`). With a word model, a word is
scored when the space after it (or the end) is emitted, and a word still being spelled pays `unk_offset`
as soon as it is no longer the beginning of any known word (as pyctcdecode does); without that, the
search would put off ending words and glue a sentence into one long unscored word. With a character
model, every character is scored.

    from meiteilon_stt.decode import BeamDecoder
    dec = BeamDecoder(lm, alpha=0.5, beta=1.0, beam=32)
    text = dec(log_probs)                          # (frames, 57) log-softmax output, numpy
"""
from __future__ import annotations

import math

import numpy as np

from .lm import EOS, NGram
from .vocab import SPACE, TOKENS, decode_ids

NEG = -1e30


def lse(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return a + math.log1p(math.exp(b - a))


def greedy(log_probs: np.ndarray) -> str:
    return decode_ids(log_probs.argmax(-1))


class BeamDecoder:
    def __init__(self, lm: NGram | None = None, alpha: float = 0.5, beta: float = 1.0, beam: int = 32,
                 prune: float = 10.0, max_tokens: int = 8, unk_offset: float = -10.0):
        self.lm, self.alpha, self.beta, self.beam = lm, alpha, beta, beam
        self.prune, self.max_tokens, self.unk_offset = prune, max_tokens, unk_offset
        self.prefixes = word_prefixes(lm) if lm is not None and lm.unit == "word" else None

    # A beam entry is keyed by its text so far; it holds (p_blank, p_nonblank, lm_score, units, words, partial).
    def _lm_word(self, words: tuple, w: str) -> float:
        return self.lm.logp(words, w)

    def __call__(self, log_probs: np.ndarray) -> str:
        if self.lm is None and self.beam <= 1:
            return greedy(log_probs)
        char_lm = self.lm is not None and self.lm.unit == "char"
        space = TOKENS.index(SPACE)
        # text -> [pb, pnb, lm, n_units, words(tuple), partial(str), last_token]
        beams = {"": [0.0, NEG, 0.0, 0, (), "", -1]}
        for t in range(log_probs.shape[0]):
            lp = log_probs[t]
            top = np.argsort(lp)[::-1][:self.max_tokens]
            cands = [int(i) for i in top if lp[i] >= lp[top[0]] - self.prune]
            if 0 not in cands:
                cands.append(0)
            nxt: dict = {}

            def add(key, pb, pnb, lm, n, words, partial, last):
                e = nxt.get(key)
                if e is None:
                    nxt[key] = [pb, pnb, lm, n, words, partial, last]
                else:
                    e[0], e[1] = lse(e[0], pb), lse(e[1], pnb)

            for text, (pb, pnb, lm, n, words, partial, last) in beams.items():
                tot = lse(pb, pnb)
                for c in cands:
                    p = float(lp[c])
                    if c == 0:                                     # blank: same text
                        add(text, tot + p, NEG, lm, n, words, partial, last)
                        continue
                    if c == last:                                  # repeat without a blank: same text
                        add(text, NEG, pnb + p, lm, n, words, partial, last)
                        if pb <= NEG:
                            continue
                        base = pb                                  # a blank came between: a new character
                    else:
                        base = tot
                    ch = TOKENS[c]
                    if c == space:
                        if not partial:                            # collapse repeated or leading spaces
                            add(text, NEG, base + p, lm, n, words, partial, c)
                            continue
                        nlm, nn = lm, n
                        if self.lm is not None and not char_lm:
                            nlm, nn = lm + self._lm_word(words, partial), n + 1
                        elif char_lm:
                            nlm, nn = lm + self.lm.logp(tuple(text[-(self.lm.order - 1):]) if self.lm.order > 1 else (), ch), n + 1
                        add(text + ch, NEG, base + p, nlm, nn, words + (partial,), "", c)
                    else:
                        nlm, nn = lm, n
                        if char_lm:
                            nlm, nn = lm + self.lm.logp(tuple(text[-(self.lm.order - 1):]) if self.lm.order > 1 else (), ch), n + 1
                        add(text + ch, NEG, base + p, nlm, nn, words, partial + ch, c)
            beams = dict(sorted(nxt.items(), key=lambda kv: self._score(kv[1]), reverse=True)[:self.beam])
        best, best_s = "", NEG
        for text, e in beams.items():
            pb, pnb, lm, n, words, partial, last = e
            if self.lm is not None:
                if not char_lm:
                    if partial:
                        lm, n, words = lm + self._lm_word(words, partial), n + 1, words + (partial,)
                    lm += self.lm.logp(words, EOS)
                else:
                    lm += self.lm.logp(tuple(text.rstrip()[-(self.lm.order - 1):]) if self.lm.order > 1 else (), EOS)
            s = lse(pb, pnb) + self.alpha * lm + self.beta * n
            if s > best_s:
                best, best_s = text, s
        return " ".join(best.split())

    def _score(self, e) -> float:
        s = lse(e[0], e[1]) + self.alpha * e[2] + self.beta * e[3]
        if self.prefixes is not None and e[5] and e[5] not in self.prefixes:
            s += self.unk_offset
        return s


def word_prefixes(lm: NGram) -> frozenset:
    """Every beginning of every word the model knows (cached on the model)."""
    p = getattr(lm, "_prefixes", None)
    if p is None:
        p = frozenset(w[:i] for (w,) in lm.counts[1] for i in range(1, len(w) + 1))
        lm._prefixes = p
    return p
