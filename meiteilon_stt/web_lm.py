"""A character n-gram language model in a compact binary form, for the browser demo.

`meiteilon_stt.lm.NGram` keeps millions of Python tuples. The page needs the same scores from a few
megabytes, so the model is rewritten in the back-off form of an ARPA file, which gives exactly the
same probabilities:

    P(w | h) = stored(h, w)            if the n-gram (h, w) is stored
             = gamma(h) * P(w | h')    otherwise (gamma = 1 when the context h is unknown)

where `stored` is the full interpolated probability and h' is h without its first character. Each
character is a number below 64, so an n-gram of up to 8 characters packs into one integer below
2**48. For every order there are two sorted tables, one for the stored probabilities and one for the
back-off weights. A table is a list of keys (stored as differences, as variable-length integers) and a
list of 16-bit log-probabilities; the whole file is gzip-compressed. `web/lm.js` reads it.

    python -m meiteilon_stt.web_lm runs/r1/decode/lm_char8.pkl.gz web/lm_char8.bin.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

from .lm import BOS, EOS, NGram

MAGIC = b"MLM1"
QUANT = 2048.0            # 16-bit log-probabilities: step 1/2048 nat, range 32 nat


def symbols(lm: NGram) -> list[str]:
    """Every character of the model, BOS and EOS first; the position is the character's number."""
    chars = sorted({c for g in lm.counts[1] for c in g})
    return [BOS, EOS] + chars


def to_backoff(lm: NGram):
    """({order: {ngram: log P}}, {order: {context: log gamma}}) for the model in back-off form."""
    stored, gamma = {}, {}
    for k in range(1, lm.order + 1):
        s, g = {}, {}
        ctx, counts, disc = lm.ctx[k], lm.counts[k], lm.disc[k]
        for h, (total, n1, n2, n3) in ctx.items():
            g[h] = math.log((disc[0] * n1 + disc[1] * n2 + disc[2] * n3) / total)
        for ng in counts:
            h, w = ng[:-1], ng[-1]
            s[ng] = math.log(lm._p(k, h, w))
        stored[k], gamma[k] = s, g
    return stored, gamma


def pack(ids: tuple, index: dict) -> int:
    key = 0
    for c in ids:
        key = key * 64 + index[c]
    return key


def table(entries: dict, index: dict) -> bytes:
    """Sorted keys as variable-length differences, then the quantized log-probabilities."""
    items = sorted((pack(k, index), v) for k, v in entries.items())
    out = bytearray(struct.pack("<I", len(items)))
    prev = 0
    for key, _ in items:
        d = key - prev
        prev = key
        while d >= 0x80:
            out.append((d & 0x7F) | 0x80)
            d >>= 7
        out.append(d)
    q = np.array([min(max(round(-v * QUANT), 0), 65535) for _, v in items], dtype="<u2")
    return bytes(out) + q.tobytes()


def build(lm: NGram) -> bytes:
    if lm.unit != "char":
        raise ValueError("only character models are supported in the browser")
    syms = symbols(lm)
    if len(syms) > 64:
        raise ValueError(f"{len(syms)} symbols do not fit 6 bits")
    index = {c: i for i, c in enumerate(syms)}
    stored, gamma = to_backoff(lm)
    head = json.dumps({"order": lm.order, "symbols": syms, "vocab_size": lm.vocab_size, "quant": QUANT},
                      ensure_ascii=False).encode()
    body = bytearray(MAGIC + struct.pack("<I", len(head)) + head)
    for k in range(1, lm.order + 1):
        body += table(stored[k], index)
        body += table(gamma[k], index)
    return gzip.compress(bytes(body), 9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lm")
    ap.add_argument("out")
    a = ap.parse_args()
    lm = NGram.load(a.lm)
    data = build(lm)
    Path(a.out).write_bytes(data)
    print(f"{a.out}: {len(data) / 1e6:.1f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
