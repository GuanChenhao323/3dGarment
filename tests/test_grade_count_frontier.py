from copy import deepcopy

from experiments.structure import grade_count_frontier as g


def test_count_criterion():
    base = {
        ("all", "original"): {"sewn": 350, "program": 106},
        ("all", "degree"): {"sewn": 353},
        ("all", "distinct"): {"sewn": 358, "program": 106},
        ("unseen", "original"): {"sewn": 39},
        ("unseen", "degree"): {"sewn": 40},
        ("unseen", "distinct"): {"sewn": 41},
        ("miss", "distinct"): {"new_order": 1},
    }
    assert g.decision(base)
    for sub, metric, value in (
        ("all", "sewn", 357),
        ("all", "program", 105),
        ("unseen", "sewn", 40),
        ("miss", "new_order", 0),
    ):
        x = deepcopy(base)
        x[sub, "distinct"][metric] = value
        assert not g.decision(x)


def test_counts_and_orders_are_separate():
    def case(i):
        fields = {
            k: {"scores": dict.fromkeys(g.METRICS, 0), "counts": [10, 10, 12, 13]}
            for k in (*g.CONTROLS, "distinct")
        }
        if i < 10:
            fields["distinct"]["scores"].update(stitches=1, both=1, graph=1, sewn=1)
        if i < 6:
            fields["original"]["scores"]["stitches"] = 1
        return {
            "miss": i < 159,
            "unseen": i < 111,
            "novel": i < 42,
            "outputs": fields,
            "calls": 4,
            "stop": "width",
            "union": {"oriented": 0, "stitches": int(i < 6)},
        }

    d = g.tables([case(i) for i in range(500)])
    r = next(
        z
        for z in d["count_frontier_pairs.csv"]
        if z["against"] == "original" and z["group"] == "miss" and z["metric"] == "sewn"
    )
    assert r["gain"] == 10 and r["gain_new_total"] == 4 and r["loss"] == 0
    # Ten new orders in all three groups, with unchanged program coverage.
    assert d["count_frontier_gate.csv"][0]["pass"] == 1
