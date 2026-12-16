"""An n-gram language model (interpolated, modified Kneser-Ney) over words or over characters.

Pure Python, so it needs no compiler and runs wherever the recognizer runs. Words suit a corpus with
few unseen words; characters suit Manipuri's long agglutinated words (225,000 distinct words in
2.5 million), where a word model meets many words it has never seen. `meiteilon_stt.decode` uses
either inside the CTC beam search; which one, and how much weight it gets, is chosen on dev data.

    lm = NGram.train(lines, order=3, unit="word")
    lm.logp(("ꯑꯩꯒꯤ",), "ꯃꯤꯡ")        # natural log of P(word | history)
    lm.save("lm.pkl.gz"); NGram.load("lm.pkl.gz")
"""
from __future__ import annotations

import gzip
import math
import pickle
from collections import Counter, defaultdict
from typing import Iterable

BOS, EOS = "<s>", "</s>"


def units(line: str, unit: str) -> list[str]:
    if unit == "word":
        return line.split()
    return list(" ".join(line.split()))          # characters, the space included


class NGram:
    def __init__(self, order: int, unit: str):
        self.order, self.unit = order, unit
        self.counts: list[dict] = []    # per order k (1..N): {ngram: count} (KN continuation counts below N)
        self.ctx: list[dict] = []       # per order k: {context: (total, n1, n2, n3plus)}
        self.disc: list[tuple] = []     # per order k: (D1, D2, D3plus)
        self.vocab_size = 0
        self._cache: dict = {}

    # ---- estimation -------------------------------------------------------------------------
    @classmethod
    def train(cls, lines: Iterable[str], order: int = 3, unit: str = "word", min_count: int = 1) -> "NGram":
        """`min_count` drops n-grams (of order 2 and up) seen fewer times, to keep the model small."""
        lm = cls(order, unit)
        top: Counter = Counter()
        start = [Counter() for _ in range(order)]             # raw counts of lower-order n-grams after <s>
        vocab = set()
        for line in lines:
            toks = units(line, unit)
            if not toks:
                continue
            vocab.update(toks)
            seq = [BOS] * (order - 1) + toks + [EOS]
            for i in range(order - 1, len(seq)):
                top[tuple(seq[i - order + 1:i + 1])] += 1
                for k in range(2, order):
                    g = tuple(seq[i - k + 1:i + 1])
                    if g[0] == BOS:
                        start[k][g] += 1
        lm.vocab_size = len(vocab) + 1                         # + </s>
        counts = [None] * (order + 1)
        counts[order] = {g: c for g, c in top.items() if c >= min_count or order == 1}
        for k in range(order - 1, 0, -1):
            # Kneser-Ney: a lower-order n-gram counts the distinct words seen before it, except at the
            # start of a sentence, where nothing can come before and the raw count is used
            cont: Counter = Counter(g[1:] for g in counts[k + 1] if g[1] != BOS)
            cont.update(start[k])
            counts[k] = dict(cont)
        lm.counts = [None] + counts[1:]
        lm.ctx = [None]
        lm.disc = [None]
        for k in range(1, order + 1):
            nk = Counter(v for v in lm.counts[k].values() if v <= 4)
            n1, n2, n3, n4 = (nk.get(i, 0) for i in (1, 2, 3, 4))
            y = n1 / (n1 + 2 * n2) if n1 + 2 * n2 else 0.5
            d = (1 - 2 * y * n2 / n1 if n1 else 0.5, 2 - 3 * y * n3 / n2 if n2 else 1.0, 3 - 4 * y * n4 / n3 if n3 else 1.5)
            lm.disc.append(tuple(min(max(x, 0.05), i + 0.95) for i, x in zip((0, 1, 2), d)))
            ctx = defaultdict(lambda: [0, 0, 0, 0])
            for g, c in lm.counts[k].items():
                s = ctx[g[:-1]]
                s[0] += c
                s[1 if c == 1 else 2 if c == 2 else 3] += 1
            lm.ctx.append({h: tuple(v) for h, v in ctx.items()})
        return lm

    # ---- scoring ----------------------------------------------------------------------------
    def _p(self, k: int, h: tuple, w: str) -> float:
        if k == 0:
            return 1.0 / (self.vocab_size + 1)                 # + 1 for unseen words
        h = h[len(h) - (k - 1):] if k > 1 else ()
        lower = self._p(k - 1, h[1:] if k > 1 else (), w)
        s = self.ctx[k].get(h)
        if s is None:
            return lower
        total, n1, n2, n3 = s
        c = self.counts[k].get(h + (w,), 0)
        d1, d2, d3 = self.disc[k]
        d = 0.0 if c == 0 else d1 if c == 1 else d2 if c == 2 else d3
        gamma = (d1 * n1 + d2 * n2 + d3 * n3) / total
        return max(c - d, 0.0) / total + gamma * lower

    def logp(self, history: tuple, w: str) -> float:
        h = tuple(([BOS] * (self.order - 1) + list(history))[-(self.order - 1):]) if self.order > 1 else ()
        key = (h, w)
        v = self._cache.get(key)
        if v is None:
            v = math.log(self._p(self.order, h, w))
            if len(self._cache) > 2_000_000:
                self._cache.clear()
            self._cache[key] = v
        return v

    def sentence_logp(self, line: str) -> float:
        toks = units(line, self.unit)
        return sum(self.logp(tuple(toks[:i]), t) for i, t in enumerate(toks)) + self.logp(tuple(toks), EOS)

    def perplexity(self, lines: Iterable[str]) -> float:
        tot, n = 0.0, 0
        for line in lines:
            toks = units(line, self.unit)
            if toks:
                tot += self.sentence_logp(line)
                n += len(toks) + 1
        return math.exp(-tot / max(n, 1))

    # ---- storage ----------------------------------------------------------------------------
    def save(self, path) -> None:
        with gzip.open(path, "wb") as fh:
            pickle.dump({"order": self.order, "unit": self.unit, "counts": self.counts, "ctx": self.ctx,
                         "disc": self.disc, "vocab_size": self.vocab_size}, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path) -> "NGram":
        with gzip.open(path, "rb") as fh:
            d = pickle.load(fh)
        lm = cls(d["order"], d["unit"])
        lm.counts, lm.ctx, lm.disc, lm.vocab_size = d["counts"], d["ctx"], d["disc"], d["vocab_size"]
        return lm
