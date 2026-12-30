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


def test_rotation_accounting():
    sizes = {r["group"]: r for r in records("rotation_groups")}
    scores = {(r["group"], r["arm"]): r for r in records("rotation_scores")}
    (gate,) = records("rotation_gate")
    assert len(sizes) == 6 and len(scores) == 24
    assert [sizes[k]["n"] for k in ("signed", "role", "unseen", "novel")] == [
        336,
        78,
        35,
        7,
    ]
    assert sizes["lost"]["n"] + sizes["control"]["n"] == 336
    for (group, arm), r in scores.items():
        g = sizes[group]
        assert (
            0
            <= r["signed"]
            <= min(r["complete"], r["panel"])
            <= max(r["panel"], r["complete"])
            <= r["n"]
            == g["n"]
        )
        assert 0 <= r["hits"] <= g["seams"]
        assert r["regain_panel"] <= r["gain"]
        assert 0 <= max(g["clamped"], g["large"]) <= g["panels"]
        assert (
            r["gain"] - r["loss"]
            == r["complete"] - scores[group, "original"]["complete"]
        )
        if group in ("role", "lost"):
            assert r["complete"] == r["gain"]
        if group == "control":
            assert r["n"] == r["complete"] + r["loss"]
        if group == "signed":
            for k in (
                "n",
                "hits",
                "panel",
                "signed",
                "complete",
                "gain",
                "loss",
                "cd_um",
                "regain_panel",
            ):
                assert r[k] == scores["lost", arm][k] + scores["control", arm][k]
    assert gate["panel_block"] + gate["edge_block"] == 78
    assert gate["edge_block"] == scores["role", "original"]["panel"]
    a, b, c = [
        scores["signed", k]["complete"] for k in ("original", "fitted", "reverse")
    ]
    assert gate["net"] == b - a and gate["over_reverse"] == b - c
    assert gate["role"] == scores["role", "fitted"]["complete"]
    assert gate["advance"] == int(b >= a + 10 and b >= c + 10 and gate["role"] >= 5)
