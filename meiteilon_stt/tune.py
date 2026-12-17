"""After training: build the language models, choose the decoder on dev data, then transcribe the test set.

    python -m meiteilon_stt.tune --checkpoint run/best.pt --packs packs/iv_train --test_packs packs/iv_valid packs/rasa_test --out run/decode

1. Language models from the training transcripts (dev clips and held-out speakers left out, as in
   `train`): a word 3-gram and a character 8-gram (`meiteilon_stt.lm`).
2. Log-probabilities of the dev and test clips are computed once (GPU if there is one) and cached.
3. For each language model, a grid of `alpha` (LM weight) and `beta` (insertion bonus) is decoded on dev
   with the beam search, in parallel processes. The best setting is kept only if it beats greedy decoding
   on dev; `decoder.json` records the choice and every score.
4. Each test set is decoded greedily and with the chosen decoder; both transcripts are written as JSON
   lines for `meiteilon_stt.evaluate`, named after the pack: `iv_valid_greedy.jsonl`, `iv_valid_lm.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data.dataset import PackedCorpus, load_items, split_dev
from .data.holdout import drop_heldout
from .decode import BeamDecoder, greedy
from .lm import NGram
from .metrics import score

LMS = {"word3": ("word", 3, 1), "char8": ("char", 8, 2)}     # name: (unit, order, min_count)
ALPHAS = (0.2, 0.35, 0.5, 0.7, 1.0, 1.4)
BETAS = (0.0, 1.0, 2.0, 3.0)
CHAR_BETAS = (0.0, 0.5, 1.0, 1.5, 2.0)


def cache_log_probs(asr, items: list[dict], path: Path) -> list[np.ndarray]:
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return [z[it["id"]].astype(np.float32) for it in items]
    corpus = PackedCorpus()
    out = []
    for s in range(0, len(items), 64):
        chunk = items[s:s + 64]
        out += asr.log_probs([(corpus.read(it), 16000) for it in chunk])
    np.savez(path, **{it["id"]: lp.astype(np.float16) for it, lp in zip(items, out)})
    return out


_W: dict = {}


def _init(lm_path):
    _W["lm"] = NGram.load(lm_path) if lm_path else None


def _decode(args):
    lp, alpha, beta, beam = args
    return BeamDecoder(_W["lm"], alpha=alpha, beta=beta, beam=beam)(lp)


def decode_all(lps, lm_path, alpha, beta, beam, workers):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(lm_path,)) as ex:
        return list(ex.map(_decode, [(lp, alpha, beta, beam) for lp in lps], chunksize=8))


def wer(items, hyps) -> dict:
    s = score([{"text": it["target"] if "target" in it else it["text"], "hyp": h} for it, h in zip(items, hyps)])["all"]
    return {"wer": s["wer"], "cer": s["cer"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--packs", nargs="+", required=True, help="the training packs (for LM text and dev clips)")
    ap.add_argument("--test_packs", nargs="*", default=[], help="packed test sets (pack --keep_all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev_per_mille", type=int, default=3)
    ap.add_argument("--max_dev", type=int, default=800)
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--lms", nargs="*", default=list(LMS))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--margin", type=float, default=0.002, help="dev WER gain needed to prefer the LM decoder")
    ap.add_argument("--max_test", type=int, default=0, help="only the first N test clips (for a trial)")
    ap.add_argument("--alphas", type=float, nargs="*", default=None)
    ap.add_argument("--keep_heldout", action="store_true", help="use the held-out speakers' text too")
    args = ap.parse_args()

    from .recognize import Recognizer
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [it for p in args.packs for it in load_items(p)]
    if not args.keep_heldout:
        items, _ = drop_heldout(items)
    train, dev = split_dev(items, args.dev_per_mille)
    dev = sorted(dev, key=lambda it: it["id"])[:args.max_dev]

    for name in args.lms:
        path = out / f"lm_{name}.pkl.gz"
        if not path.exists():
            unit, order, mc = LMS[name]
            lm = NGram.train((it["target"] for it in train), order=order, unit=unit, min_count=mc)
            lm.save(path)
            print(f"{name}: dev perplexity {lm.perplexity(it['target'] for it in dev):.1f}", flush=True)

    asr = Recognizer(args.checkpoint)
    dev_lp = cache_log_probs(asr, dev, out / "dev_logprobs.npz")
    report = {"greedy": wer(dev, [greedy(lp) for lp in dev_lp]), "grid": {}}
    print("dev greedy", report["greedy"], flush=True)
    best = {"lm": None, "wer": report["greedy"]["wer"]}
    for name in args.lms:
        betas = CHAR_BETAS if LMS[name][0] == "char" else BETAS
        for a in args.alphas or ALPHAS:
            for b in betas:
                hyps = decode_all(dev_lp, str(out / f"lm_{name}.pkl.gz"), a, b, args.beam, args.workers)
                r = wer(dev, hyps)
                report["grid"][f"{name} a={a} b={b}"] = r
                print(f"dev {name} alpha {a} beta {b}: {r}", flush=True)
                if r["wer"] < best["wer"]:
                    best = {"lm": f"lm_{name}.pkl.gz", "alpha": a, "beta": b, "beam": args.beam, "wer": r["wer"]}
    if best["lm"] is not None and report["greedy"]["wer"] - best["wer"] < args.margin:
        best = {"lm": None, "wer": report["greedy"]["wer"], "note": "no LM setting beat greedy by the margin"}
    report["chosen"] = best
    (out / "decoder.json").write_text(json.dumps({**best, "report": report}, indent=1))
    print("chosen", best, flush=True)

    for pack in args.test_packs:
        name = Path(pack).name
        test = load_items(pack)
        if args.max_test:
            test = test[:args.max_test]
        test_lp = cache_log_probs(asr, test, out / f"{name}_logprobs.npz")
        outs = {"greedy": [greedy(lp) for lp in test_lp]}
        if best["lm"] is not None:
            outs["lm"] = decode_all(test_lp, str(out / best["lm"]), best["alpha"], best["beta"], best["beam"], args.workers)
        for k, hyps in outs.items():
            path = out / f"{name}_{k}.jsonl"
            with open(path, "w", encoding="utf-8") as fh:
                for it, h in zip(test, hyps):
                    row = {kk: it.get(kk) for kk in ("id", "text", "duration", "speaker_id", "scenario", "style", "gender")
                           if kk in it}
                    fh.write(json.dumps({**row, "hyp": h}, ensure_ascii=False) + "\n")
            print(f"{name} {k}: written to {path}", flush=True)


if __name__ == "__main__":
    main()
