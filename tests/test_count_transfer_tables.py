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


def test_height_transfer():
    rows = records("count_transfer_scores")
    scores = {(r["group"], r["arm"]): r for r in rows}
    assert len(scores) == len(rows) == 18
    for r in records("height_drawing_scores"):
        if r["arm"] != "height":
            continue
        s = scores[r["group"], r["policy"]]
        for k, v in r.items():
            if r["policy"] == "raw" and k in (
                "full_rule",
                "self_bad",
                "self_pass",
                "joint",
                "hits",
                "plain_hits",
                "ease_hits",
                "gather_hits",
                "oriented",
                "unmapped",
                "wrong",
                "downstream",
                "ordered_joint",
                "off_order",
            ):
                assert not s[k]
            elif k not in ("arm", "policy"):
                assert s[k] == v
    for (g, arm), r in scores.items():
        assert (
            r["valid"]
            + r["solver_failed"]
            + r["generation_rejected"]
            + r["relation_rejected"]
            == r["n"]
        )
        assert 0 <= r["peak_um"] <= 10000
        assert r["joint"] <= r["verified"] <= r["strict"] <= r["t2"] <= r["valid"]
        if arm != "raw":
            assert r["oriented"] == sum(
                r[k] for k in ("unmapped", "wrong", "downstream", "ordered_joint")
            )
            assert r["joint"] == r["ordered_joint"] + r["off_order"]
            assert r["joint"] <= min(r["full_rule"], r["self_pass"])
    pairs = records("count_transfer_pairs")
    assert (
        len(pairs)
        == len({(v["group"], v["control"], v["metric"]) for v in pairs})
        == 141
    )
    for v in pairs:
        a = scores[v["group"], "aligned"]
        b = scores[v["group"], v["control"]]
        m = v["metric"]
        if m.endswith("_ppm"):
            key = m.replace("_ppm", "_sum")
            assert abs(v["delta"] - (a[key] - b[key]) / a["n"]) < 0.51
        else:
            assert a[m] - b[m] == v["higher"] - v["lower"]
            assert abs(v["delta"] - 1e6 * (a[m] - b[m]) / a["n"]) < 0.51
    (primary,) = [
        v
        for v in pairs
        if (v["group"], v["control"], v["metric"]) == ("all", "predicted", "joint")
    ]
    (gate,) = records("count_transfer_gate")
    assert gate["paired"] == int(primary["lo"] > 0)
    assert gate["advance"] == int(all(v for k, v in gate.items() if k != "advance"))
    for v in records("count_transfer_cost"):
        assert v["computed"] <= 2 * v["n"] and v["fallback"] <= v["n"]
