import csv
from pathlib import Path


def rows(name):
    p = Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    with p.open(encoding="utf8") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_cross_generator_partition():
    data = rows("cross_generator_scores")
    for tag, n in (("all", 500), ("novel", 42), ("unseen", 111)):
        z = {(r["subset"], r["method"]): r for r in data if r["support"] == tag}
        for subset in {r["subset"] for r in data}:
            old = z[subset, "menu"]
            assert old["n"] == z[subset, "either"]["n"]
            for k in (
                "incidence",
                "oriented",
                "exact",
                "joint",
                "complete",
                "verified",
                "exact_joint",
                "incidence_joint",
            ):
                x, y, u = [z[subset, a][k] for a in ("geometry", "program", "either")]
                assert max(x, y) <= u <= min(x + y, old["n"])
        assert z["total", "menu"]["n"] == n
        assert z["total", "menu"]["complete"] + z["missing", "menu"]["n"] == n
        for m in ("menu", "geometry", "program", "either"):
            for k in ("n", "complete", "incidence", "joint", "verified", "exact_joint"):
                assert z["wrong_graph", m][k] == sum(
                    z[j, m][k]
                    for j in ("panels", "stitches", "degrees", "multiplicity")
                )
                assert z["missing", m][k] == sum(
                    z[j, m][k] for j in ("wrong_graph", "order", "free", "exact")
                )


def test_graph_partitions_agree():
    data = rows("cross_generator_scores")
    parts = rows("multiplicity_scores")
    for tag in ("all", "novel", "unseen"):
        for method in ("menu", "geometry", "program"):
            g = [r for r in parts if (r["support"], r["method"]) == (tag, method)]
            v = next(
                r
                for r in data
                if (r["support"], r["method"], r["subset"]) == (tag, method, "total")
            )
            assert len(g) == 9 and sum(r["n"] for r in g) == v["n"]
            assert next(r["n"] for r in g if r["reason"] == "correct") == v["incidence"]
            assert all(0 <= r["order"] <= r["contracted"] <= r["n"] for r in g)
    assert (
        sum(
            r["correct"]
            for r in rows("multiplicity_overlap")
            if r["support"] == "all" and r["reason"] != "correct"
        )
        == rows("cross_generator_decision")[0]["graphs"]
    )


def test_presence_controls_and_gate():
    scores = rows("presence_scores")
    idx = {(r["support"], r["method"]): r for r in scores}
    for r in scores:
        assert r["local_drop"] == 0
        assert r["n"] == r["incidence"] + sum(
            v for k, v in r.items() if k.startswith("fail_")
        )
        assert (
            r["exact"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["both"]
            <= r["valid"]
            <= r["n"]
        )
    for v in rows("presence_pairs"):
        assert v["ppm"] == 2000 * (v["gain"] - v["loss"])
        assert (
            v["gain"] - v["loss"]
            == idx["all", v["method"]][v["metric"]] - idx["all", "joint"][v["metric"]]
        )
    d = rows("presence_decision")[0]
    assert d["redraw"] == int(
        all(d[m] for m in ("intervals", "shift", "contour", "novel"))
    )


def test_redraw_success_requires_whole_witness():
    scores = rows("redraw_scores")
    idx = {(r["support"], r["proposal"]): r for r in scores}
    for r in scores:
        assert (
            r["valid"]
            + sum(
                r[k]
                for k in (
                    "rejected",
                    "unsupported",
                    "drawing_failed",
                    "solver_failed",
                    "relation_rejected",
                )
            )
            == r["n"]
        )
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= r["verified"]
            <= r["complete"]
            <= r["valid"]
        )
        assert r["incidence_verified"] <= min(r["verified"], r["incidence"])
    for r in rows("redraw_transfers"):
        m = r["metric"]
        g = r["support"]
        a, b = [idx[g, k][m] for k in ("geometry", "program")]
        assert max(a, b) <= r["either_redraw"] <= min(a + b, r["n"])
        assert r["control"] == idx[g, "joint"][m]
        for k in ("control", "original"):
            assert r["either_redraw"] - r[k] == r[k + "_gain"] - r[k + "_loss"]
    d = rows("redraw_decision")[0]
    assert d["consider_selection"] == int(
        d["verified_graphs"] >= 5 and d["added_verified"] >= 10
    )


def test_partner_inventory():
    data = rows("partner_inventory")
    assert [r["n"] for r in data] == [500, 387, 69, 59, 111, 42]
    for r in data:
        for k in ("adj_", "graph_"):
            assert r[k + "base"] + r[k + "gain"] == r[k + "mode"] + r[k + "loss"]
            assert r[k + "distinct"] <= r[k + "multiple"] <= r["available"] <= r["n"]
            assert (
                r["available"] <= r[k + "classes"] <= r[k + "choices"] <= r["support"]
            )
            for label in ("named_", "anon_"):
                assert (
                    sum(
                        r[k + label + t]
                        for t in ("both", "target_only", "pred_only", "neither")
                    )
                    == r["n"]
                )
    x = data[3]
    assert x["adj_base"] == 0 and x["adj_named_both"] == 47
    assert rows("partner_decision") == [
        {
            "both": x["adj_named_both"],
            "target_only": x["adj_named_target_only"],
            "next": "instructions",
        }
    ]


def test_partner_flag_scores_and_diagnostics():
    data = rows("flag_adjacency")
    z = {(r["support"], r["arm"]): r for r in data}
    assert len(z) == len(data) == 32
    for r in data:
        base = z[r["support"], "joint"]
        assert (
            r["n"] == base["n"]
            and r["correct"] == base["correct"] + r["gains"] - r["losses"]
        )
        assert (
            r["losses"] <= base["correct"] and r["gains"] <= base["n"] - base["correct"]
        )
    for r in rows("flag_contrasts"):
        assert r["target"] + r["original"] + r["tie"] == r["n"] == 47
    assert z["both", "flags"]["correct"] == z["both", "shift"]["correct"] == 17
    assert z["all", "flags"]["correct"] < min(
        z["all", k]["correct"] for k in ["joint", "shift", "frequency", "direct"]
    )
    assert rows("flag_decision") == [{"recovered": 17, "advance": 0}]
