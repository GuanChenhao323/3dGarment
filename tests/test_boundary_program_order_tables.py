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


def test_order_controls():
    earlier = {
        (r["group"], r["arm"]): r
        for k in ("boundary_energy", "ordinal")
        for r in records(k + "_scores")
    }
    data = records("boundary_order")
    assert len(data) == len({(r["group"], r["arm"], r["ring"]) for r in data}) == 36
    for r in data:
        ref = earlier[r["group"], r["arm"]]
        assert r["n"] == ref["n"]
        assert (
            r["structure"]
            == r["mode_structure"]
            == ref["exact" if r["ring"] == "exact" else "oriented"]
        )
        for prefix in ("", "mode_"):
            assert (
                0
                <= r[prefix + "full"]
                <= r[prefix + "side_ok"]
                <= r[prefix + "type_ok"]
                <= r["structure"]
            )
        assert r["full"] - r["mode_full"] == r["pred_only"] - r["mode_only"]


def test_decomposition():
    t = {(r["group"], r["arm"], r["ring"]): r for r in records("boundary_order")}
    data = records("boundary_transitions")
    assert len(data) == len({(r["group"], r["arm"], r["ring"]) for r in data}) == 30
    for r in data:
        a, b = [t[r["group"], k, r["ring"]] for k in ("height", r["arm"])]
        gain, loss = [
            sum(r[j + "_" + v] for v in ("kind", "side", "value", "full"))
            for j in ("gain", "loss")
        ]
        assert gain + loss + r["neither"] + r["kept"] == r["n"]
        assert r["kept"] + gain == b["structure"]
        assert r["kept"] + loss == a["structure"]
        assert r["kept_gain"] + r["kept_loss"] <= r["kept"]
        assert (
            b["full"] - a["full"]
            == r["gain_full"] - r["loss_full"] + r["kept_gain"] - r["kept_loss"]
        )
