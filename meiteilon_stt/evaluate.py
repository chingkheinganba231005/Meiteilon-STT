"""Score transcripts written by `meiteilon_stt.transcribe` or `meiteilon_stt.tune`: WER, CER and CER
without spaces, pooled over the set, then per group: scenario (IndicVoices), style (Rasa), gender, and
`speakers`: "unseen" for the speakers held out of MeiteiLon STT's training
(`meiteilon_stt/data/heldout_speakers.txt`), "seen" for the others. Strict and folded (see
`meiteilon_stt.text`).

    python -m meiteilon_stt.evaluate results/indicconformer_valid.jsonl [more.jsonl ...] --json results/scores.json

`file.jsonl@hyp_rnnt` scores another transcript field of the same file (default `hyp`).

With several files it also scores each system on the utterances that all of them transcribed, so the
numbers compare like with like.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data.holdout import mark
from .metrics import score
from .text import normalize

BY = ("speakers", "scenario", "speakers_scenario", "style", "gender")


def load(path: str | Path) -> list[dict]:
    path, _, field = str(path).partition("@")
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if field:
        rows = [{**r, "hyp": r[field]} for r in rows]
    return mark(rows)


def name_of(path: str) -> str:
    path, _, field = path.partition("@")
    return Path(path).stem + (f"@{field}" if field else "")


def usable(rows: list[dict]) -> list[dict]:
    """Drop utterances whose reference is empty once tags and punctuation are removed (nothing to
    recognize, and a rate over zero words is undefined)."""
    return [r for r in rows if normalize(r.get("text", ""))]


def evaluate(rows: list[dict], by: tuple[str, ...] = BY) -> dict:
    by = tuple(k for k in by if any(k in r for r in rows))
    return {"strict": score(rows, fold=False, by=by), "folded": score(rows, fold=True, by=by)}


def fmt(s: dict) -> str:
    return f"WER {100 * s['wer']:5.1f}  CER {100 * s['cer']:5.1f}  CER-nospace {100 * s['cer_nospace']:5.1f}  ({s['n']} utts, {s['words']} words)"


def report(name: str, res: dict) -> None:
    print(f"== {name}")
    for mode in ("strict", "folded"):
        print(f"  {mode:7s} all        {fmt(res[mode]['all'])}")
    for k, groups in res["strict"].items():
        if k == "all":
            continue
        for g, s in groups.items():
            print(f"  strict  {k}={g:12s} {fmt(s)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", help="write all scores here")
    args = ap.parse_args()

    sets = {name_of(f): usable(load(f)) for f in args.files}
    out = {name: evaluate(rows) for name, rows in sets.items()}
    for name, res in out.items():
        report(name, res)
    if len(sets) > 1:
        common = set.intersection(*({r["id"] for r in rows} for rows in sets.values()))
        print(f"\n== on the {len(common)} utterances all systems transcribed")
        out["_common"] = {}
        for name, rows in sets.items():
            res = evaluate([r for r in rows if r["id"] in common], by=())
            out["_common"][name] = res
            print(f"  {name:28s} strict {fmt(res['strict']['all'])}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
