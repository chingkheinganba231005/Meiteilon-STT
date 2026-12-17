"""AI4Bharat IndicVoices (CC-BY-4.0): natural Manipuri speech from many speakers, transcribed in
Meitei Mayek. Gated on Hugging Face: accept the terms once with the account of your token.

    from meiteilon_stt.data.indicvoices import download, rows
    files = download("valid", out="data/indicvoices")      # 1 parquet file, 0.3 GB, 5.3 h
    for r in rows(files):                                   # dicts: id, audio (16 kHz float32), text, ...
        ...
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Iterator

import numpy as np

REPO = "ai4bharat/IndicVoices"
LANG = "manipuri"
META = ("text", "duration", "speaker_id", "scenario", "task_name", "gender", "age_group", "district")


def download(split: str = "valid", out: str | Path = "data/indicvoices", shards: list[int] | None = None) -> list[Path]:
    """Download the parquet files of a split ("train" has 53, "valid" 1). `shards` picks a subset."""
    from huggingface_hub import hf_hub_download
    names = shard_names(split)
    if shards is not None:
        names = [names[i] for i in shards]
    return [Path(hf_hub_download(REPO, n, repo_type="dataset", local_dir=str(out))) for n in names]


def shard_names(split: str) -> list[str]:
    """The parquet files of a split. Lists only the Manipuri folder: the whole repo (every language)
    is slow to list and the listing sometimes times out."""
    from huggingface_hub import HfApi
    files = HfApi().list_repo_tree(REPO, path_in_repo=LANG, repo_type="dataset")
    return sorted(f.path for f in files if f.path.startswith(f"{LANG}/{split}-") and f.path.endswith(".parquet"))


def decode(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav, sr


def records(path: str | Path, batch_size: int = 64) -> Iterator[dict]:
    """Each clip of one parquet file, audio still encoded (`audio_bytes`). `id` is the audio file name
    without extension."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols = [c for c in META if c in pf.schema_arrow.names] + ["audio_filepath"]
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        for r in batch.to_pylist():
            a = r.pop("audio_filepath")
            yield {**r, "id": Path(a["path"]).stem, "audio_bytes": a["bytes"]}


def rows(files: list[str | Path], with_audio: bool = True, batch_size: int = 64, reader=records) -> Iterator[dict]:
    """Every utterance of the files, in order, with the audio decoded (`audio`, `sample_rate`)."""
    for f in files:
        for r in reader(f, batch_size):
            b = r.pop("audio_bytes")
            if with_audio:
                r["audio"], r["sample_rate"] = decode(b)
            yield r
