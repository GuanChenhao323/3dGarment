import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_text_rescue():
    rows = records("description_rescue")
    idx = {(r["group"], r["subset"], r["arm"]): r for r in rows}
    assert len(idx) == len(rows) == 60
    for (g, s, k), r in idx.items():
        base = idx[g, s, "silent"]
        assert 0 <= r["exact"] <= r["oriented"] <= r["incidence"] <= r["n"] == base["n"]
        assert 0 <= r["gain_after_totals"] <= r["incidence_gain"]
        for m in ("incidence", "oriented", "exact"):
            assert r[m] - base[m] == r[m + "_gain"] - r[m + "_loss"]
            if k in ("caption", "shift"):
                for d in ("_gain", "_loss"):
                    assert r[m + d] == idx[g, "all", k][m + d]
    for r in records("silent_scores"):
        if r["support"] == "all" and r["method"] in (
            "joint",
            "silent",
            "caption",
            "shift",
        ):
            assert all(
                idx["all", "all", r["method"]][m] == r[m]
                for m in ("incidence", "oriented", "exact")
            )
    a = idx["missing", "all", "caption"]
    assert [
        a[k]
        for k in (
            "n",
            "incidence",
            "incidence_gain",
            "incidence_loss",
            "gain_after_totals",
        )
    ] == [116, 19, 12, 7, 2]
    assert idx["novel_missing", "all", "caption"]["oriented"] == 2
    assert records("description_rescue_gate") == [
        {"gain": 1, "shift": 1, "novel": 1, "train": 1}
    ]
