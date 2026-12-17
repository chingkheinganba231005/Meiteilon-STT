"""The corpora the tools read: IndicVoices (training and the main test set) and Rasa (a test of voices
never heard in training). Each module has `shard_names(split)`, `download(split, out)`, `records(file)`
(clips with encoded audio) and `rows(files)` (decoded audio)."""
from __future__ import annotations

from types import ModuleType

NAMES = ("indicvoices", "rasa")


def corpus(name: str) -> ModuleType:
    if name == "indicvoices":
        from . import indicvoices
        return indicvoices
    if name == "rasa":
        from . import rasa
        return rasa
    raise SystemExit(f"unknown corpus {name!r}; one of {NAMES}")
