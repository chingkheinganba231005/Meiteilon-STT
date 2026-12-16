"""Word and character error rates, pooled over a test set (total edits over total reference length).

* WER: on words of the normalized text.
* CER: on characters of the normalized text, spaces included (the usual definition).
* CER without spaces: writers split suffixes and compounds differently (ꯑꯗꯨꯒꯨꯝꯕ / ꯑꯗꯨ ꯒꯨꯝꯕ), so a
  word-boundary disagreement is not a recognition error; this rate ignores them.
"""
from __future__ import annotations

from collections import defaultdict

from rapidfuzz.distance import Levenshtein

from .text import normalize


def counts(reference: str, hypothesis: str, fold: bool = False) -> dict:
    r, h = normalize(reference, fold), normalize(hypothesis, fold)
    rw, hw = r.split(), h.split()
    rn, hn = r.replace(" ", ""), h.replace(" ", "")
    return {"word_errors": Levenshtein.distance(rw, hw), "words": len(rw),
            "char_errors": Levenshtein.distance(r, h), "chars": len(r),
            "char_errors_nospace": Levenshtein.distance(rn, hn), "chars_nospace": len(rn)}


def pooled(items: list[dict]) -> dict:
    tot = defaultdict(int)
    for c in items:
        for k, v in c.items():
            if isinstance(v, int):
                tot[k] += v
    return {"wer": tot["word_errors"] / max(1, tot["words"]),
            "cer": tot["char_errors"] / max(1, tot["chars"]),
            "cer_nospace": tot["char_errors_nospace"] / max(1, tot["chars_nospace"]),
            "n": len(items), "words": tot["words"]}


def score(rows: list[dict], fold: bool = False, by: tuple[str, ...] = ()) -> dict:
    """rows: dicts with `text` (reference) and `hyp`, plus any grouping keys. Returns the pooled
    scores, and per value of each key in `by`."""
    per = [{**counts(r["text"], r["hyp"], fold), **{k: r.get(k) for k in by}} for r in rows]
    out = {"all": pooled(per)}
    for k in by:
        groups = defaultdict(list)
        for p in per:
            groups[p[k]].append(p)
        out[k] = {str(g): pooled(v) for g, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    return out
