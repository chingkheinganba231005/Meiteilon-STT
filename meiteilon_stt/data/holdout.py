"""Speakers kept out of training, so that the test split also measures voices the recognizer never heard.

IndicVoices has no test split of its own, and its `valid` split, which everyone reports on, shares every
one of its 293 speakers with the training split. A score there says how well a recognizer knows those
people's voices, not how well it hears a stranger. So `heldout_speakers.txt` names 60 of the 293. Their
clips are left out of everything the recognizer learns from: the acoustic model (`train`) and the
language models (`tune`). `evaluate` then scores the test split on them ("unseen") and on the other 233
("seen") separately. The other systems in the comparison were trained on IndicVoices, so to them all 293
are familiar voices.

The list was made once, with

    python -m meiteilon_stt.data.holdout --train_meta train_meta.parquet

The speakers are drawn in a fixed pseudo-random order (a hash of the speaker id), with as many women and
men as in the test split. Whatever a speaker's share of the training audio, it is not looked at.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

FILE = Path(__file__).with_name("heldout_speakers.txt")
SEED = "meiteilon-stt-heldout-v1"


def heldout_speakers(path: str | Path = FILE) -> frozenset[str]:
    path = Path(path)
    if not path.exists():
        return frozenset()
    return frozenset(ln.split()[0] for ln in path.read_text(encoding="utf-8").splitlines()
                     if ln.strip() and not ln.startswith("#"))


def drop_heldout(items: list[dict], speakers: frozenset[str] | None = None) -> tuple[list[dict], dict]:
    """The items without the held-out speakers' clips, and how much was left out."""
    speakers = heldout_speakers() if speakers is None else speakers
    kept = [it for it in items if it.get("speaker_id") not in speakers]
    gone = [it for it in items if it.get("speaker_id") in speakers]
    return kept, {"clips": len(gone), "hours": sum(it.get("duration") or 0 for it in gone) / 3600,
                  "speakers": len({it["speaker_id"] for it in gone})}


def mark(rows: list[dict], speakers: frozenset[str] | None = None) -> list[dict]:
    """Add `speakers`: "unseen" or "seen" to the IndicVoices rows (those with a speaker id), and
    `speakers_scenario` ("unseen Extempore", ...): the held-out speakers' clips lean towards extempore
    speech, so seen and unseen are compared within a scenario."""
    speakers = heldout_speakers() if speakers is None else speakers
    out = []
    for r in rows:
        sid = r.get("speaker_id")
        if sid and not str(sid).startswith("rasa_"):
            r = {**r, "speakers": "unseen" if sid in speakers else "seen"}
            if r.get("scenario"):
                r["speakers_scenario"] = f"{r['speakers']} {r['scenario']}"
        out.append(r)
    return out


def order_key(speaker_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{speaker_id}".encode()).hexdigest()


def choose(test: list[dict], n: int = 60) -> list[str]:
    """`n` speakers of the test clips (dicts with speaker_id and gender), in proportion to each gender's
    share of the test split's speakers, taken in the hash order."""
    gender = {}
    for r in test:
        gender.setdefault(r["speaker_id"], r.get("gender") or "Unknown")
    by_g = defaultdict(list)
    for s, g in gender.items():
        by_g[g].append(s)
    quota = {g: round(n * len(v) / len(gender)) for g, v in by_g.items()}
    while sum(quota.values()) != n:              # rounding: adjust the largest group
        g = max(by_g, key=lambda k: len(by_g[k]))
        quota[g] += 1 if sum(quota.values()) < n else -1
    chosen = []
    for g, ss in sorted(by_g.items()):
        chosen += sorted(ss, key=order_key)[:quota[g]]
    return sorted(chosen, key=order_key)


def train_metadata(out: str | Path) -> Path:
    """Speaker and duration of every training clip, read from the parquet files' columns over HTTP
    (no audio is downloaded): about 15 MB of reads, 10 minutes."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from .indicvoices import REPO, shard_names
    fs = HfFileSystem()
    tabs = []
    for name in shard_names("train"):
        with fs.open(f"datasets/{REPO}/{name}", block_size=1 << 20) as fh:
            tabs.append(pq.ParquetFile(fh).read(columns=["speaker_id", "duration", "scenario", "gender"]))
        print(name, flush=True)
    pq.write_table(pa.concat_tables(tabs), out)
    return Path(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--data", default="data/indicvoices", help="where the valid parquet file is (downloaded if missing)")
    ap.add_argument("--train_meta", default="data/indicvoices/train_meta.parquet",
                    help="speaker and duration of the training clips (read from the Hub if missing)")
    ap.add_argument("--out", default=str(FILE))
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from .indicvoices import download, rows
    test = list(rows(download("valid", args.data), with_audio=False))
    meta = Path(args.train_meta)
    if not meta.exists():
        meta.parent.mkdir(parents=True, exist_ok=True)
        train_metadata(meta)
    train = pq.read_table(meta).to_pylist()
    chosen = choose(test, args.n)
    cs = set(chosen)

    train_h = Counter()
    for r in train:
        train_h[r["speaker_id"]] += r["duration"] / 3600
    test_clips, test_s, gender = Counter(), Counter(), {}
    for r in test:
        test_clips[r["speaker_id"]] += 1
        test_s[r["speaker_id"]] += r["duration"]
        gender[r["speaker_id"]] = r.get("gender") or "Unknown"

    def share(rows_, key, weight):
        tot, sel = Counter(), Counter()
        for r in rows_:
            tot[r[key]] += weight(r)
            if r["speaker_id"] in cs:
                sel[r[key]] += weight(r)
        return {k: (sel[k], tot[k]) for k in sorted(tot)}

    all_train_h = sum(train_h.values())
    left_h = sum(train_h[s] for s in chosen)
    lines = [
        "# Speakers held out of MeiteiLon STT's training (see meiteilon_stt/data/holdout.py).",
        f"# {len(chosen)} of the {len(test_s)} speakers of the IndicVoices Manipuri test split (valid), "
        f"{sum(test_clips[s] for s in chosen)} of its {len(test)} clips, "
        f"{sum(test_s[s] for s in chosen) / 3600:.2f} of its {sum(test_s.values()) / 3600:.2f} h.",
        f"# Their training clips: {left_h:.1f} of {all_train_h:.1f} h ({100 * left_h / all_train_h:.1f} %), "
        "left out of the acoustic model and the language models.",
        "# Test hours by scenario, held out / all: " + ", ".join(
            f"{k} {a / 3600:.2f} / {b / 3600:.2f}" for k, (a, b) in share(test, "scenario", lambda r: r["duration"]).items()),
        "# speaker_id  gender  test_clips  test_minutes  train_hours",
    ]
    lines += [f"{s}  {gender[s]}  {test_clips[s]}  {test_s[s] / 60:.1f}  {train_h[s]:.2f}" for s in chosen]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main()
