from tests.test_degree_forest_tables import records


def test_nested_prefix_support():
    rows = records("count_prefix_scores")
    tab = {(r["group"], r["budget"], r["arm"]): r for r in rows}
    assert len(tab) == len(rows) == 30
    for (g, n, a), r in tab.items():
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42}[g]
        assert (
            0
            <= r["full"]
            <= r["directed"]
            <= r["kind"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["real3"]
            <= r["both"]
            <= min(r["panels"], r["stitches"])
            <= r["valid"]
            <= r["n"]
        )
        assert (
            r["exact"] <= r["oriented"]
            and r["lookup_full"] <= r["lookup_directed"] <= r["oriented"]
        )
        assert r["kind"] <= r["real5"] <= r["real3"]
        assert (
            r["hit_full"]
            <= r["hit_directed"]
            <= r["hit_signed"]
            <= r["hint5"]
            <= r["trained5"]
            <= r["trained3"]
        )
        assert r["hit_full"] <= r["full"] and r["hit_signed"] <= r["oriented"]
        assert r["hint3"] <= r["trained3"]
        for j in ("3", "5"):
            assert r["hit" + j] <= min(r[k + j] for k in ("real", "follow", "hint"))
        if n == 4:
            assert all(r[k] >= tab[g, 1, a][k] for k in r if k not in ("arm", "group"))
        if a in ("expanded", "five"):
            assert (
                r["hint3"]
                == tab[g, n, {"expanded": "triple", "five": "hidden"}[a]]["hint3"]
            )
        else:
            assert r["hint5"] == r["follow5"] == 0
    for g in ("all", "unseen", "novel"):
        row = tab[g, 1, "height"]
        for old in records("proposal_intact"):
            if (
                old["family"] == "learned"
                and old["group"] == g
                and old["metric"]
                in ("both", "oriented", "commands", "exact", "incidence")
            ):
                assert (
                    row["full" if old["metric"] == "commands" else old["metric"]]
                    == old["spatial"]
                )


def test_paired_decisions():
    tab = {
        (r["group"], r["budget"], r["arm"]): r for r in records("count_prefix_scores")
    }
    pairs = records("count_prefix_pairs")
    assert len(pairs) == 96
    for r in pairs:
        a, b = (tab[r["group"], r["budget"], r[k]] for k in ("arm", "control"))
        m = r["metric"]
        d = a[m] - b[m]
        assert d == r["gain"] - r["loss"]
        assert r["shared"] <= min(a["oriented"], b["oriented"])
        assert r["shared_loss"] <= r["loss"] and r["shared_gain"] <= r["gain"]
        assert r["delta_ppm"] == round(1e6 * d / a["n"])
    for r in records("count_prefix_gate"):
        n = r["budget"]
        for g, k, m in [
            ("all", "full", "full"),
            ("unseen", "unseen_directed", "directed"),
            ("unseen", "unseen_order", "oriented"),
        ]:
            assert r[k] == tab[g, n, r["arm"]][m] - tab[g, n, r["control"]][m]
        assert r["advance"] == int(
            r["full"] >= 5
            and r["unseen_order"] >= 0
            and (n == 1 or r["unseen_directed"] >= 2)
        )
