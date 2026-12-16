"""The recognizer's output alphabet: CTC blank, the word space and the Meitei Mayek block.

Meitei Mayek is an alphabetic syllabary written left to right with spaces between words, so
characters are a natural output unit: 57 symbols cover every transcript, with no out-of-vocabulary
words and no tokenizer to train. The full stop (U+ABEB) is left out because scoring ignores
punctuation; the heavy-tone mark (lum iyek, U+ABEC) and the digits are kept although IndicVoices
spells numbers out and marks no tone, so other text can be used without changing the model.
"""
from __future__ import annotations

from .text import normalize

BLANK = "<blank>"
SPACE = " "
LETTERS = [chr(c) for c in range(0xABC0, 0xABEB)] + ["\uABEC", "\uABED"]   # letters, signs, lum and apun iyek
DIGITS = [chr(c) for c in range(0xABF0, 0xABFA)]
TOKENS = [BLANK, SPACE] + LETTERS + DIGITS
INDEX = {t: i for i, t in enumerate(TOKENS)}


def target(text: str) -> str | None:
    """The normalized transcript to train on, or None if it holds a character outside the alphabet
    (Latin letters, other scripts) or nothing at all."""
    t = normalize(text)
    if not t or any(c not in INDEX for c in t):
        return None
    return t


def encode(text: str) -> list[int]:
    return [INDEX[c] for c in text]


def decode_ids(ids) -> str:
    """Greedy CTC: merge repeats, drop blanks, tidy spaces."""
    out, prev = [], -1
    for i in ids:
        i = int(i)
        if i != prev and i != 0:
            out.append(TOKENS[i])
        prev = i
    return " ".join("".join(out).split())
