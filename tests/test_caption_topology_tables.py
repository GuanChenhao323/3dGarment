from grade_caption_topology import METHODS, METRICS, SUBSETS, gate

from tests.test_published_sewn_maps import table


def test_caption_transition_counts():
    rows = table("caption_topology_scores", "support", "method")
    ctr = table("caption_topology_pairs", "support", "control", "metric")
    decision = table("caption_topology_gate")[()]
    prior = table("balance_plans", "support", "method")
    assert len(rows) == len(METHODS) * len(SUBSETS)
    assert len(ctr) == 7 * 3 * len(METRICS)
    assert decision == gate(rows)
    for (tag, k), r in rows.items():
        assert SUBSETS[tag] == r["n"]
        assert r["n"] >= r["with_text"] >= 0
        assert r["n"] >= r["valid"] >= max(r["panels"], r["stitches"])
        assert (
            min(r["panels"], r["stitches"])
            >= r["both"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= 0
        )
        if k == "joint" and (tag, k) in prior:
            assert prior[tag, k] == {m: v for m, v in r.items() if m != "with_text"}
        if tag == "all":
            for m, v in r.items():
                assert v == sum(
                    rows[s, k][m] for s in ("available", "missing", "unqueried")
                )
            assert r["with_text"] == 337
        if tag in ("missing", "unqueried"):
            assert r["with_text"] == 0
            assert rows[tag, "caption"] == rows[tag, "shift"]
    for (tag, k, m), r in ctr.items():
        a = rows[tag, k]
        assert 0 <= r["gain"] <= a["n"] - a[m]
        assert 0 <= r["loss"] <= a[m]
        assert r["gain"] - r["loss"] == rows[tag, "caption"][m] - a[m]
        assert round(1e6 * (r["gain"] - r["loss"]) / a["n"]) == r["delta_ppm"]
        if k == "shift" and tag == "available":
            assert all(r[v] == ctr["all", k, m][v] for v in ("gain", "loss"))


def test_structural_turnover_partition():
    import pytest
    from audit_caption_changes import LABELS, ORDER, N, compare

    with pytest.raises(ValueError, match="Non-nested"):
        compare([0, 1], [0, 0])
    data = table("caption_turnover", "support", "reference", "level")
    scores = table("caption_topology_scores", "support", "method")
    original = table("replay_sewn_inventory", "support", "reference", "level")
    assert len(data) == len(N) * len(LABELS) * len(ORDER)
    for tag, n in N.items():
        for label in LABELS:
            items = [data[tag, label, s] for s in ORDER]
            for key in ("gain", "loss"):
                total = "gained" if key == "gain" else "lost"
                assert sum(x["first_" + key] for x in items) == items[-1][total]
            for k, r in zip(ORDER, items, strict=True):
                assert (
                    r["n"] == n and r["joint"] + r["gained"] == r["caption"] + r["lost"]
                )
                if tag in ("all", "close", "unseen", "novel"):
                    expected = (
                        original[tag, "common", k]["before"]
                        if label == "archive"
                        else original[tag, "full", k]["after"]
                    )
                    assert r["joint"] == expected
                if label == "archive" and (tag, "joint") in scores and k in METRICS:
                    for method in ("joint", "caption"):
                        assert r[method] == scores[tag, method][k]
                if tag == "all":
                    for name, value in r.items():
                        assert (
                            value
                            == data["seen", label, k][name]
                            + data["unseen", label, k][name]
                        )
