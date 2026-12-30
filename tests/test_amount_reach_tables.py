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


def test_motion_partitions():
    data = records("amount_reach_scores")
    s = {r["subset"]: r for r in data}
    assert len(s) == len(data) == 8
    for r in data:
        assert 0 <= r["relaxed"] <= r["outside"] <= r["n"] - r["satisfied"]
        assert r["excluded_seams"] >= r["relaxed"]
        assert 0 <= r["late"] <= r["satisfied"] <= r["n"]
        assert max(r["raw_over"], r["early"], r["final_over"]) <= r["n"]
    for m in set(s["all"]) - {"subset", "max_final_um"}:
        assert (
            s["all"][m]
            == s["ease"][m] + s["gather"][m]
            == s["late_pass"][m] + s["late_miss"][m]
        )
        assert s["late_miss"][m] == s["gain"][m] + s["neither"][m]
    for v in records("amount_oracle_scores"):
        if v["arm"] != "original":
            assert s[v["group"]][v["arm"]] == v["joint"]
    assert s["gain"]["n"] == s["gain"]["outside"] == s["gain"]["final_over"] == 25
    assert s["gain"]["relaxed"] == 15


def test_translation_invariance(monkeypatch):
    import numpy as np
    import pytest

    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from experiments.structure.amount_reach import radius

    d = np.array([[0, 0], [10, -12], [-7, 3]])
    assert radius(d) == 16
    assert radius(d + np.array([200, -700])) == radius(d)
    assert radius(np.array([[12, 13], [12, 13]])) == 0
