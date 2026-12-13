import pytest
from match_gather_budget import ARMS, RISKS, choose, counts, summarize


def test_release_before_scoring():
    m = ARMS[0]
    z = [
        {
            "slot": i,
            m: {
                **dict.fromkeys(RISKS, 0.7),
                "kept": int(i != 2),
                "conditional": x,
                "length": i,
            },
        }
        for i, x in enumerate((0.5, 0.1, 0.8, 0.6))
    ]
    v = choose(z, m)
    assert (
        v["conditional"] == [3, 0] and v["length"] == [3, 1] and v["window"] == [0, 1]
    )
    row = {
        "pool": [
            {"slot": i, "state": "ok" if i == 1 else "conflict", "other": 1}
            for i in (0, 1, 3)
        ],
        "selected": v,
        "gate": {},
    }
    c = counts(row)
    assert c[-1, 1] == pytest.approx(4 / 3)
    out = summarize([{k: row for k in ARMS}])
    assert out["summary.csv"][0]["caught_milli"] == 2000
    assert out["pairs.csv"][12]["delta_milli"] == 667
