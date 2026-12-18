import csv
from pathlib import Path

import pytest
from grade_closure_fallback import COUNTS, METHODS, advance, join
from select_closure_fallback import choose


@pytest.mark.parametrize(
    "before,after,expected",
    [
        ((0, 0), (0, 1), (1, 1)),
        ((0, 1), (0, 1), (1, 0)),
        ((1, 1), (0, 1), (1, 1)),
        ((0, 0), (1, 1), (0, 0)),
        ((0, 0), (0, 0), (1, 0)),
        ((1, 0), (1, 0), (0, 0)),
    ],
)
def test_policy(before, after, expected):
    def evidence(cut, own):
        return {"failed": ["spike"] if cut else [], "own": own}

    z = choose(evidence(*before), evidence(*after))
    assert (z["cut_only"], z["strict"]) == expected


def test_rejection_is_retained():
    s = dict.fromkeys(COUNTS, 0)
    s["generation_rejected"] = 1
    r = join({}, {"stats": dict.fromkeys(METHODS, s)})
    for row in r["arms"]["strict"].values():
        assert row["generation_rejected"] == 1 and sum(row.values()) == 1


def test_reject_changed_decision():
    flags = {
        m: {"failed": [], "own": 1, "cut_only": int(m != "raw"), "strict": 0}
        for m in METHODS
    }
    s = {**dict.fromkeys(COUNTS, 0), "own": 1, "ok": 1}
    r = {
        "stats": dict.fromkeys(METHODS, s),
        "proofs": {key: {"failed": []} for key in METHODS},
    }
    assert join(flags, r)["arms"]["strict"]["direct"]["swaps"] == 0
    flags["direct"]["strict"] = 1
    with pytest.raises(ValueError, match="Choice drift"):
        join(flags, r)
    flags["direct"]["own"] = 0
    with pytest.raises(ValueError, match="reproduce"):
        join(flags, r)


def read(k):
    p = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("closure_fallback_" + k + ".csv")
    )
    with p.open(encoding="ascii") as f:
        return [
            {k: (v if k in ("method", "policy") else int(v)) for k, v in z.items()}
            for z in csv.DictReader(f)
        ]


def test_public_scores():
    rows = read("scores")
    assert len(rows) == 2 * len(METHODS)
    for policy in ("cut_only", "strict"):
        by = {z["method"]: z for z in rows if z["policy"] == policy}
        for m in METHODS:
            z = by[m]
            assert z["n"] == 500 and z["generation_rejected"] == 32
            assert z["cut"] <= 11 and z["past_ten"] <= z["swaps"] <= 468
            assert z["joint"] <= z["clean"] <= z["t2"]
            for k in ("clean", "joint", "t2"):
                assert z[k] - by["raw"][k] == z[k + "_gain"] - z[k + "_loss"]
                assert z[k + "_gain"] + z[k + "_loss"] <= z["swaps"]
        if policy == "strict":
            for d in read("gate"):
                assert d["advance"] == advance(by[d["method"]], by)
    cuts = {z["method"]: z for z in read("cuts")}
    assert [
        cuts["direct"][k]
        for k in ("new", "repaired", "spike", "self_intersection", "degenerate_edge")
    ] == [54, 1, 40, 31, 4]
