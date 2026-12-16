"""Text normalization for scoring Meitei Mayek transcripts.

Scoring compares what was said, not how it was punctuated or tagged:

* Unicode NFC;
* annotation tags such as `<unintelligible>` or `<noise>` are removed (they are not words);
* punctuation is removed: the Meitei Mayek full stop (U+ABEB, ꯫), Indic dandas, ASCII and general
  punctuation;
* white space is collapsed.

`fold=True` also merges spellings that sound the same and that transcribers use interchangeably:
the I coda written with Lonsum I (U+ABE2, ꯢ) or with the letter I (U+ABCF, ꯏ). The main scores are
reported without folding, so they can be compared with other work; folded scores are reported
beside them.
"""
from __future__ import annotations

import re
import unicodedata

TAG = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")
PUNCT = re.compile(r"[\u0021-\u002F\u003A-\u0040\u005B-\u0060\u007B-\u007E\u00A0-\u00BF\u0964\u0965"
                   r"\u2000-\u206F\u3000-\u303F\uABEB\uAAF0\uAAF1]")
FOLD = str.maketrans({"\uABE2": "\uABCF"})

MEITEI = re.compile(r"[\uABC0-\uABFF\uAAE0-\uAAFF]")


def normalize(text: str, fold: bool = False) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = TAG.sub(" ", text)
    text = PUNCT.sub(" ", text)
    if fold:
        text = text.translate(FOLD)
    return " ".join(text.split())


def is_meitei(text: str, min_share: float = 0.5) -> bool:
    """Is most of the (non-space) text Meitei Mayek?"""
    chars = [c for c in text if not c.isspace()]
    return bool(chars) and sum(bool(MEITEI.match(c)) for c in chars) / len(chars) >= min_share
