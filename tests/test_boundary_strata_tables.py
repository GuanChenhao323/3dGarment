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


def test_original_drawing_totals():
    z = {(r["group"], r["boundary"]): r for r in records("boundary_strata")}
    assert len(z) == 7
    pop = [z["signed", "exact"], z["signed", "sewn"], z["all", "unsigned"]]
    assert [r["n"] for r in pop] == [211, 125, 164]
    for k, value in zip(
        ("a", "m", "free", "a_joint", "m_joint", "free_joint", "unseen", "novel"),
        (199, 194, 191, 102, 98, 82, 111, 42),
        strict=True,
    ):
        assert sum(r[k] for r in pop) == value
    for (group, _), r in z.items():
        if group == "all":
            continue
        assert r["panel_block"] + r["edge_block"] + r["a"] == r["n"]
        for k in ("m", "free", "rotated"):
            assert r[k] - r["a"] == r[k + "_gain"] - r[k + "_loss"]
    w = records("boundary_within")
    assert len(w) == 9
    for r in w:
        assert r["better"] + r["worse"] <= r["groups"] <= min(r["exact"], r["sewn"])
        for k in ("exact", "sewn"):
            assert r[k] <= z[r["group"], k]["n"]
        assert abs(r["gap_ppm"]) <= 1000000
