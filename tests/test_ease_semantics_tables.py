import csv
from pathlib import Path

from grade_ease_endpoint import decide


def rows(name):
    with (Path("reports") / f"ease_{name}.csv").open(newline="") as f:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_origins_and_declarations():
    a = rows("origins")
    for stage in ("shard", "encoded"):
        z = {r["source"]: r for r in a if r["stage"] == stage}
        total = z.pop("all")
        assert total["seams"] == 1089 and z["explicit"]["seams"] == 1000
        for k in ("seams", "interval", "point", "rounded_zero"):
            assert sum(r[k] for r in z.values()) == total[k]
    r = {(v["scenario"], v["arm"]): v for v in rows("scenarios")}
    assert len(r) == 30
    for (_, k), v in r.items():
        for f in ("t2", "verified", "joint"):
            if f == "joint" and k.endswith("_raw"):
                assert v[f] == -1
                continue
            assert 0 <= r["all", k][f] <= r["explicit", k][f] <= r["original", k][f]
            assert 0 <= r["original", k][f] - v[f] <= v["exposed_" + f]
    for v in rows("scenario_pairs"):
        s, k = v["scenario"], v["metric"]
        diff = r[s, "program_emitted"][k] - r[s, v["control"]][k]
        assert diff == v["gain"] - v["loss"] and 2000 * diff == v["mean_ppm"]


def test_intervention():
    controls = {(v["scenario"], v["arm"]): v for v in rows("scenarios")}
    scores = rows("endpoint_scores")
    data = {r["arm"] + "_" + r["policy"]: r for r in scores}
    assert len(data) == 6 and sum(r["changed"] for r in scores) == 210
    for r in scores:
        assert (
            r["n"]
            == 500
            == sum(
                r[k]
                for k in (
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "no_match",
                    "ok",
                )
            )
        )
        for k in ("t2", "verified", "joint"):
            assert 0 <= r["fixed_" + k] <= r[k]
            if r["policy"] == "interval":
                assert r[k] == controls["original", r["arm"]][k]
                assert r["fixed_" + k] == controls["explicit", r["arm"]][k]
    for t in rows("endpoint_decision"):
        k = t["arm"]
        assert decide(data[k + "_endpoint"], data[k + "_interval"], 1) == t["advance"]
    for c in rows("endpoint_pairs"):
        f = c["metric"]
        d = data[c["left"]][f] - data[c["right"]][f]
        if f.endswith("_ppm"):
            assert abs(d - c["mean_ppm"]) <= 1
        else:
            assert d == c["up"] - c["down"]
            assert 2000 * d == c["mean_ppm"]


def test_source_attribution():
    from trace_ease_losses import classify

    a, b = ("p", 0), ("q", 1)
    op = ["ease", a, b, 0.04]
    expected = ("ease", None, 0.03, 200)
    assert classify(op, expected, a, True) == "compatible"
    assert classify(op, expected, b, True) == "side"
    assert classify(op, ("ease", None, 0.08, 200), a, True) == "amount"
    assert classify(op, ("seam_equal", None, None, 200), a, True) == "plain"
    assert classify(["seam_equal", a, b], expected, a, True) == "adjacent"


def test_loss_breakdown():
    events = rows("endpoint_losses")
    assert sum(v["designs"] for v in events) == 18
    assert sum(v["seams"] for v in events) == 34
    for v in events:
        assert v["designs"] == v["with_over"] == v["own"]
        assert (
            v["seams"]
            == v["predicted_pass"]
            == sum(v[k] for k in ("plain", "side", "amount"))
        )
        assert v["remapped"] == v["cut"] == 0
        diff = next(
            x
            for x in rows("endpoint_pairs")
            if x["left"] == v["arm"] + "_endpoint" and x["metric"] == "verified"
        )
        assert diff["down"] == v["designs"] and not diff["up"]
