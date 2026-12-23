"""Reconcile crossed predictions with both controls and the earlier oracle."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_crossed_layouts():
    rows = read("visual_cross")
    data = {(x["subset"], x["layout"], x["reader"]): x for x in rows}
    assert len(data) == len(rows) == 108
    orig = {
        (x["subset"], x["layout"]): x
        for x in read("role_tree")
        if x["method"] == "direct"
    }
    ref = cells("supplied_roles")
    for (t, p, m), x in data.items():
        b = data[t, p, "mean"]
        assert all(
            b[k] == x[k] for k in ("n", "nodes", "cap", "empty", "graph", "exact")
        )
        assert (
            int(x["n"]) - int(x["empty"])
            >= int(x["graph"])
            >= int(x["exact"])
            >= int(x["kind"])
            >= int(x["direction"])
            >= int(x["amount"])
        )
        if m == "mean" and p in ("mean", "supplied"):
            y = orig[t, "flat" if p == "mean" else p]
            assert all(x[k] == y[k] for k in ("kind", "direction", "amount"))
            if p == "supplied":
                assert y["amount"] == ref[t, "adjacent"]["amount"]
    pairs = read("visual_cross_pairs")
    assert (
        len(pairs)
        == len(
            {
                (
                    r["subset"],
                    r["layout"],
                    r["reader"],
                    r["base_layout"],
                    r["base_reader"],
                    r["metric"],
                )
                for r in pairs
            }
        )
        == 510
    )
    for r in pairs:
        a, b = [
            int(data[r["subset"], r[x + "layout"], r[x + "reader"]][r["metric"]])
            for x in ("", "base_")
        ]
        assert a - b == int(r["gain"]) - int(r["loss"])


def test_shared_misses():
    rows = read("visual_cross_limits")
    assert len(rows) == 3
    for r in rows:
        d = {k: int(v) for k, v in r.items() if k != "subset"}
        assert d["previous_kind"] == {"all": 319, "unseen": 37, "novel": 9}[r["subset"]]
        assert d["rescued_seams"] <= d["shared_seams"]
        assert d["mean_rescued"] == 0
        assert (
            max(v for k, v in d.items() if k.endswith("_rescued")) <= d["rescued_seams"]
        )
        for k in ("kind", "direction", "amount"):
            assert d["union_" + k] - d["previous_" + k] == d["recovered_" + k]
            assert d["union_" + k] >= d["seam_" + k] >= d["supplied_" + k]
            assert all(
                d["cross_" + k] >= d[p + k] for p in ("own_", "layout_", "reader_")
            )
    conf = read("visual_cross_confusion")
    assert len(conf) == 54
    for row in conf:
        assert int(row["seams"]) == sum(
            int(row[k]) for k in ("seam_equal", "ease", "gather")
        )
        assert int(row["amount"]) <= int(row["direction"]) <= int(row[row["truth"]])


def test_screens():
    data = {(x["subset"], x["layout"], x["reader"]): x for x in read("visual_cross")}
    g = read("visual_cross_gate")[0]

    def get(t, m, k="amount", reader=None):
        return int(data[t, m, reader or m][k])

    for m in ("product", "square", "vision", "cells"):
        hit = (
            get("all", m) >= get("all", "mean") + 5
            and get("all", m, "exact") >= get("all", "mean", "exact") - 5
        )
        hit = (
            hit
            and get("all", m, "cap") == 0
            and all(get(t, m) >= get(t, "mean") for t in ("unseen", "novel"))
        )
        assert int(g[m]) == int(hit)
    limits = {v["subset"]: v for v in read("visual_cross_limits")}
    assert int(g["interaction"]) == int(
        g["product"] == "1"
        and get("all", "product")
        > max(get("all", "square"), get("all", "product", reader="shift"))
    )
    assert int(g["shared"]) == int(int(limits["novel"]["recovered_kind"]) >= 5)
    assert int(g["localize"]) == int(
        g["product"] == "0"
        and int(limits["all"]["cross_amount"]) >= get("all", "mean") + 5
    )
