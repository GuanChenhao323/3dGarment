from experiments.structure.transfer_neighbors import decision
from tests.test_plan_evidence_tables import read


def test_transfer_routes():
    scores = {(r["support"], r["method"]): r for r in read("transfer_neighbors")}
    assert len(scores) == 12
    assert [decision(scores)] == read("transfer_neighbor_gate")
    for r in read("neighbor_scores"):
        if r["input"] != "image" or r["method"] not in ("neighbor", "coupled"):
            continue
        v = scores[r["support"], "original" if r["method"] == "neighbor" else "coupled"]
        assert all(r[k] == v[k] for k in r if k not in ("method", "input"))
    routes = read("transfer_neighbor_routes")
    pairs = read("transfer_neighbor_pairs")
    assert len(routes) == 24 and len(pairs) == 54
    for p in pairs:
        tag, m, k = p["support"], p["baseline"], p["metric"]
        s = scores[tag, "neighbor"]
        assert p["gain"] - p["loss"] == s[k] - scores[tag, m][k]
        if k in ("oriented", "full") and m == "original":
            cases = [v for v in routes if v["support"] == tag and v["metric"] == k]
            assert sum(v["n"] for v in cases) == s["n"]
            assert sum(v["n"] * v["new"] for v in cases) == s["incidence"]
            assert sum(v["n"] * v["old"] for v in cases) == scores[tag, m]["incidence"]
            for outcome in ("gain", "loss"):
                assert sum(v[outcome] for v in cases) == p[outcome]


def test_instruction_attribution():
    audit = read("neighbor_choices")
    assert len(audit) == 30
    for name, f, baseline in (
        ("initial", "neighbor_pairs", "predicted"),
        ("transfer", "transfer_neighbor_pairs", "coupled"),
    ):
        for p in read(f):
            if p["baseline"] != baseline or p.get("input", "image") != "image":
                continue
            k = p["metric"]
            if k not in ("oriented", "exact", "direction", "full"):
                continue
            for labels in (("same", "size", "different"), ("known", "new")):
                cases = [
                    v
                    for v in audit
                    if v["method"] == name
                    and v["support"] == p["support"]
                    and v["group"] in labels
                ]
                assert (
                    sum(v["n"] for v in cases)
                    == {"all": 500, "unseen": 111, "novel": 42}[p["support"]]
                )
                for outcome in ("gain", "loss"):
                    assert sum(v[k + "_" + outcome] for v in cases) == p[outcome]
    for v in audit:
        if v["group"] == "same":
            assert (
                v["oriented_gain"]
                == v["oriented_loss"]
                == v["exact_gain"]
                == v["exact_loss"]
                == 0
            )
        assert v["changed"] <= v["n"]
        assert (
            v["changed"]
            <= v["kind_changes"] + v["side_changes"] + v["value_changes"]
            <= v["shared"]
        )
