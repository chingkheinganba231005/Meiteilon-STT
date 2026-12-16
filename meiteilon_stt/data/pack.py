"""Pack a corpus into one file of encoded audio plus a JSON-lines index, for fast random access.

The IndicVoices parquet files keep audio in row groups of about 1,000 clips (100 MB), so reading one
clip at random means reading its whole group. Packing copies each clip's FLAC bytes once into
`audio.bin` and writes one line per kept clip to `items.jsonl` (offset, size, duration, normalized
text, speaker, scenario, gender). Shards are downloaded one at a time and deleted once packed, so the
disk holds the packed corpus (about 24 GB for the 432 h of IndicVoices Manipuri train) and one shard.
Resumable: a shard listed in `done.txt` is skipped and a half-written one is rolled back.

    python -m meiteilon_stt.data.pack --split train --out /content/packs/iv_train
    python -m meiteilon_stt.data.pack --split valid --out /content/packs/iv_valid --keep_all
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from ..vocab import target
from .indicvoices import LANG, META, REPO

MIN_SEC, MAX_SEC = 0.3, 30.0


def keep(text: str, duration: float, keep_all: bool = False) -> str | None:
    """The training target if the clip is usable: text inside the alphabet and a duration CTC can
    learn from (at most 30 s, so a batch fits; a 20 ms frame per output character at least)."""
    t = target(text)
    if keep_all:
        return t if t is not None else ""
    if t is None or not (MIN_SEC <= duration <= MAX_SEC) or len(t) > duration * 50 * 0.9:
        return None
    return t


def shard_names(split: str) -> list[str]:
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                  if f.startswith(f"{LANG}/{split}-") and f.endswith(".parquet"))


def pack(split: str, out: str | Path, shards: list[int] | None = None, keep_all: bool = False,
         tmp: str | None = None) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done_file, items_file, bin_file = out / "done.txt", out / "items.jsonl", out / "audio.bin"
    done = done_file.read_text().split() if done_file.exists() else []
    # roll back anything written after the last completed shard
    good = [ln for ln in (items_file.read_text(encoding="utf-8").splitlines() if items_file.exists() else [])
            if ln.strip() and json.loads(ln)["shard"] in done]
    items_file.write_text("".join(ln + "\n" for ln in good), encoding="utf-8")
    end = max((json.loads(ln)["offset"] + json.loads(ln)["nbytes"] for ln in good), default=0)
    with open(bin_file, "ab") as fh:
        fh.truncate(end)

    names = shard_names(split)
    if shards is not None:
        names = [names[i] for i in shards]
    stats = {"kept": 0, "dropped": 0, "hours": 0.0}
    tmp = tmp or tempfile.mkdtemp(prefix="iv_")
    for name in names:
        if name in done:
            continue
        path = Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=tmp))
        pf = pq.ParquetFile(path)
        cols = [c for c in META if c in pf.schema_arrow.names] + ["audio_filepath"]
        with open(bin_file, "ab") as fb, open(items_file, "a", encoding="utf-8") as fi:
            offset = fb.tell()
            for batch in pf.iter_batches(batch_size=256, columns=cols):
                for r in batch.to_pylist():
                    a = r.pop("audio_filepath")
                    t = keep(r["text"], r["duration"], keep_all)
                    if t is None:
                        stats["dropped"] += 1
                        continue
                    b = a["bytes"]
                    fb.write(b)
                    item = {"id": Path(a["path"]).stem, "shard": name, "offset": offset, "nbytes": len(b),
                            "duration": r["duration"], "target": t, "text": r["text"],
                            **{k: r.get(k) for k in ("speaker_id", "scenario", "gender", "task_name")}}
                    fi.write(json.dumps(item, ensure_ascii=False) + "\n")
                    offset += len(b)
                    stats["kept"] += 1
                    stats["hours"] += r["duration"] / 3600
        with open(done_file, "a") as fh:
            fh.write(name + "\n")
        os.remove(path)
        print(f"{name}: {stats['kept']} kept, {stats['dropped']} dropped, {stats['hours']:.1f} h so far", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, nargs="*", help="pack only these shard numbers (for a trial)")
    ap.add_argument("--keep_all", action="store_true", help="keep every clip (for a test set)")
    ap.add_argument("--tmp", help="where shards are downloaded before packing")
    args = ap.parse_args()
    print(pack(args.split, args.out, args.shards, args.keep_all, args.tmp))


if __name__ == "__main__":
    main()
