"""AI4Bharat Rasa (CC-BY-4.0), Manipuri: two professional voice artists, a woman and a man, recorded in a
studio. They read in 15 styles: news, books, Wikipedia, conversation, commands, names, assistant prompts
and six emotions. Neither voice is in IndicVoices, so the test split measures voices, a microphone and a
way of speaking that the recognizer never heard in training. Gated "auto" on Hugging Face: the account of
the token accepts the terms once (the MeiteiLon TTS training already needed this).

Test split: 3 parquet files, 1.8 GB of 48 kHz audio.

    from meiteilon_stt.data import rasa
    for r in rasa.rows(rasa.download("test")):      # id, text, duration, speaker_id, gender, style, audio
        ...
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .indicvoices import rows as _rows

REPO = "ai4bharat/Rasa"
CONFIG = "Manipuri"


def shard_names(split: str = "test") -> list[str]:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_tree(REPO, path_in_repo=CONFIG, repo_type="dataset")
    return sorted(f.path for f in files if f.path.startswith(f"{CONFIG}/{split}-") and f.path.endswith(".parquet"))


def download(split: str = "test", out: str | Path = "data/rasa", shards: list[int] | None = None) -> list[Path]:
    from huggingface_hub import hf_hub_download
    names = shard_names(split)
    if shards is not None:
        names = [names[i] for i in shards]
    return [Path(hf_hub_download(REPO, n, repo_type="dataset", local_dir=str(out))) for n in names]


def speaker(gender: str | None, name: str) -> str:
    """F or M: from the gender field, else from the file name (MNI_F_NEWS_00001)."""
    g = str(gender or "").strip().upper()
    if g[:1] in ("F", "M"):
        return g[0]
    parts = name.split("_")
    return parts[1].upper() if len(parts) > 1 else "U"


def records(path: str | Path, batch_size: int = 64) -> Iterator[dict]:
    """Each clip of one parquet file, audio still encoded (`audio_bytes`), with the same fields as
    IndicVoices where there is one: the speaker is `rasa_F` or `rasa_M`, and the reading style is `style`."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols = [c for c in ("filename", "text", "gender", "style", "duration", "audio") if c in pf.schema_arrow.names]
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        for r in batch.to_pylist():
            name = str(r.get("filename") or "").removesuffix(".wav")
            spk = speaker(r.get("gender"), name)
            yield {"id": name, "text": r.get("text") or "", "duration": float(r.get("duration") or 0.0),
                   "speaker_id": f"rasa_{spk}", "gender": {"F": "Female", "M": "Male"}.get(spk, "Unknown"),
                   "style": r.get("style"), "audio_bytes": r["audio"]["bytes"]}


def rows(files: list[str | Path], with_audio: bool = True, batch_size: int = 64) -> Iterator[dict]:
    return _rows(files, with_audio, batch_size, reader=records)
