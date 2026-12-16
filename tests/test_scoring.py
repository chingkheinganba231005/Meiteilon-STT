import json

import pytest

from meiteilon_stt.evaluate import evaluate, usable
from meiteilon_stt.metrics import counts, pooled, score
from meiteilon_stt.text import is_meitei, normalize


def test_normalize_drops_tags_and_punctuation():
    assert normalize("<unintelligible> ꯑꯩꯒꯤ  ꯃꯤꯡ ꯫") == "ꯑꯩꯒꯤ ꯃꯤꯡ"
    assert normalize("[noise] ꯑꯁꯤ, ꯑꯗꯨ।") == "ꯑꯁꯤ ꯑꯗꯨ"
    assert normalize("") == ""


def test_normalize_nfc_and_fold():
    # Lonsum I and the letter I are the same sound at the end of a syllable
    assert normalize("ꯇꯥꯢ") != normalize("ꯇꯥꯏ")
    assert normalize("ꯇꯥꯢ", fold=True) == normalize("ꯇꯥꯏ", fold=True)


def test_is_meitei():
    assert is_meitei("ꯑꯩꯒꯤ ꯃꯤꯡ")
    assert not is_meitei("hello world")
    assert not is_meitei("")


def test_counts_exact_match_is_zero():
    c = counts("ꯑꯩꯒꯤ ꯃꯤꯡ", "ꯑꯩꯒꯤ ꯃꯤꯡ ꯫")
    assert c["word_errors"] == c["char_errors"] == c["char_errors_nospace"] == 0
    assert c["words"] == 2


def test_word_split_counts_as_word_errors_but_not_nospace_errors():
    c = counts("ꯑꯗꯨꯒꯨꯝꯕ", "ꯑꯗꯨ ꯒꯨꯝꯕ")
    assert c["word_errors"] == 2      # one substitution, one insertion
    assert c["char_errors"] == 1      # the space
    assert c["char_errors_nospace"] == 0


def test_pooled_is_total_edits_over_total_length():
    a = counts("ꯑ ꯕ", "ꯑ ꯕ")          # 0 of 2 words
    b = counts("ꯒ ꯗ ꯈ ꯌ", "ꯒ ꯗ")      # 2 of 4 words
    assert pooled([a, b])["wer"] == pytest.approx(2 / 6)


def test_score_groups():
    rows = [{"text": "ꯑ ꯕ", "hyp": "ꯑ ꯕ", "scenario": "Read"},
            {"text": "ꯒ ꯗ", "hyp": "ꯒ", "scenario": "Conversation"}]
    s = score(rows, by=("scenario",))
    assert s["scenario"]["Read"]["wer"] == 0
    assert s["scenario"]["Conversation"]["wer"] == 0.5
    assert s["all"]["wer"] == 0.25


def test_usable_drops_tag_only_references():
    rows = [{"id": "a", "text": "<noise>", "hyp": ""}, {"id": "b", "text": "ꯑ", "hyp": "ꯑ"}]
    assert [r["id"] for r in usable(rows)] == ["b"]


def test_evaluate_skips_missing_group_keys():
    res = evaluate([{"text": "ꯑ", "hyp": "ꯑ", "gender": "Female"}])
    assert set(res["strict"]) == {"all", "gender"}
    assert set(res) == {"strict", "folded"}
    json.dumps(res, ensure_ascii=False)
