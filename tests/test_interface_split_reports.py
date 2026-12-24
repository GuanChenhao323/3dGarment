from paper.plot_closure_transfer import read


def test_proposal_ceilings():
    rows = read("interface_split_counts")
    m = {(r["group"], r["bank"]): r for r in rows}
    assert len(m) == len(rows) == 25
    for (g, k), r in m.items():
        n = int(r["n"])
        assert sum(int(r[f]) for f in ("stitches", "above", "below", "bracket")) == n
        assert (
            0
            <= int(r["exact"])
            <= int(r["collapsed"])
            <= int(r["oriented"])
            <= int(r["incidence"])
            <= int(r["both"])
            <= min(int(r["stitches"]), int(r["panels"]))
            <= n
        )
        assert int(r["fixed_free"]) <= int(r["interfaces"]) <= int(r["panels"])
        for f in (
            "stitches",
            "panels",
            "both",
            "oriented",
            "exact",
            "fixed_free",
            "interfaces",
        ):
            assert (
                int(r[f])
                <= int(m[g, "union"][f])
                <= int(m[g, "four"][f]) + int(m[g, "nine"][f])
            )
    assert int(m["miss", "joint"]["stitches"]) == 0
    assert int(m["miss", "joint"]["panels"]) == 79
    for a in read("interface_split_gate"):
        r = m[a["group"], a["bank"]]
        assert a["hits"] == r[a["metric"]]
        assert int(a["pass"]) == int(2 * int(a["hits"]) >= int(r["n"]))
