from meiteilon_stt.data.holdout import FILE, choose, drop_heldout, heldout_speakers, mark
from meiteilon_stt.data.rasa import speaker


def _test_rows(n_f=30, n_m=60):
    rows = []
    for g, n in (("Female", n_f), ("Male", n_m)):
        for i in range(n):
            rows += [{"speaker_id": f"S{g[0]}{i:03d}", "gender": g, "duration": 5.0}] * 3
    return rows


def test_choose_is_fixed_and_keeps_the_gender_balance():
    rows = _test_rows()
    a, b = choose(rows, 12), choose(list(reversed(rows)), 12)
    assert a == b and len(set(a)) == 12
    assert sum(s.startswith("SF") for s in a) == 4      # 30 of 90 speakers are women: 4 of 12
    assert all(s.startswith(("SF", "SM")) for s in a)


def test_drop_and_mark():
    items = [{"speaker_id": "a", "duration": 3600.0}, {"speaker_id": "b", "duration": 1800.0}, {"speaker_id": "a", "duration": 0.0}]
    kept, gone = drop_heldout(items, frozenset({"a"}))
    assert kept == [items[1]] and gone == {"clips": 2, "hours": 1.0, "speakers": 1}
    rows = mark([{"speaker_id": "a", "scenario": "Read"}, {"speaker_id": "b"}, {"speaker_id": "rasa_F"}, {"text": "x"}],
                frozenset({"a"}))
    assert [r.get("speakers") for r in rows] == ["unseen", "seen", None, None]
    assert rows[0]["speakers_scenario"] == "unseen Read" and "speakers_scenario" not in rows[1]


def test_the_shipped_list():
    speakers = heldout_speakers()
    assert FILE.exists() and len(speakers) == 60
    assert all(s.startswith("S") for s in speakers)


def test_rasa_speaker():
    assert speaker("Female", "MNI_M_NEWS_00001") == "F"
    assert speaker("", "MNI_M_NEWS_00001") == "M"
    assert speaker(None, "odd") == "U"
