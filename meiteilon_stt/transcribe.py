"""Transcribe a test set with a recognizer and write one JSON line per utterance (resumable).

    python -m meiteilon_stt.transcribe --system indicconformer --split valid --out results/indicconformer_valid.jsonl

Each line holds the id, the reference text and grouping fields (scenario, gender, ...) and `hyp`.
Score it with `python -m meiteilon_stt.evaluate`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

SYSTEMS = ("indicconformer", "indicconformer600m")


def load_system(name: str, threads: int | None = None):
    if name == "indicconformer":
        from .baselines.indicconformer import IndicConformer
        return IndicConformer(threads=threads)
    if name == "indicconformer600m":
        from .baselines.indicconformer600m import IndicConformer600M
        return IndicConformer600M(threads=threads)
    raise SystemExit(f"unknown system {name!r}; one of {SYSTEMS}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--data", default="data/indicvoices", help="where the IndicVoices parquet files go")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_utts", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    from .data.indicvoices import download, rows
    files = download(args.split, args.data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(ln)["id"] for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()}
    asr = load_system(args.system, args.threads)
    t0, n, audio_s = time.time(), 0, 0.0
    pending: list[dict] = []

    def flush(fh):
        nonlocal n, audio_s
        hyps = asr.transcribe_batch([(r["audio"], r["sample_rate"]) for r in pending])
        for r, h in zip(pending, hyps):
            audio_s += len(r["audio"]) / r["sample_rate"]
            r.pop("audio"), r.pop("sample_rate")
            fh.write(json.dumps({**r, "hyp": h}, ensure_ascii=False) + "\n")
        fh.flush()
        n += len(pending)
        pending.clear()
        el = time.time() - t0
        print(f"\r{n + len(done)} utterances, {audio_s / 3600:.2f} h new audio, real-time factor {el / max(audio_s, 1e-9):.3f}",
              end="", flush=True)

    with out.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(rows(files)):
            if args.max_utts and i >= args.max_utts:
                break
            if r["id"] in done:
                continue
            pending.append(r)
            if len(pending) >= args.batch:
                flush(fh)
        if pending:
            flush(fh)
    print()


if __name__ == "__main__":
    main()
