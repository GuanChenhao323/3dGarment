import pytest
from paired_sampling import BASE, METHODS, MODES, effect, tables


def test_paired_counts():
    v = effect([1, -1, 1, 0, 0])
    assert (v["gain"], v["loss"], v["delta_ppm"]) == (2, 1, 200000)
    assert v["lo_ppm"] <= 0 < v["hi_ppm"]


def test_original_replay_and_denominator():
    def record(k, i):
        t, s, v = BASE[k]
        return {
            "t2": int(i < t),
            "strict": int(i < s),
            "complete": int(i < s),
            "verified": int(i < v),
        }

    rows = [
        {"scores": {k: {m: record(k, i) for m in MODES} for k in METHODS}}
        for i in range(500)
    ]
    t = tables(rows)
    assert all(r["loss"] == r["gain"] == 0 for r in t["sampling_changes.csv"])
    with pytest.raises(ValueError):
        tables(rows[:-1])
    rows[0]["scores"]["emitted"]["original"]["t2"] = 0
    with pytest.raises(ValueError):
        tables(rows)
