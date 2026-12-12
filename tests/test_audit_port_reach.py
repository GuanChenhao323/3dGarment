from audit_port_reach import eligible, summary


def test_enroll():
    g = [
        {
            "rank": i,
            "ports": {"collapsed": int(i > 1), "exact": int(i == 12)},
            "unseen": int(i > 9),
        }
        for i in range(1, 13)
    ]
    assert [r["rank"] for r in eligible(g, True)] == [*range(2, 10), 12]
    assert len(eligible(g, False)) == 11
    r = summary(
        [
            {
                "unseen": v["unseen"],
                "exact": v["ports"]["exact"],
                "stats": {"feasible": 1},
            }
            for v in eligible(g, False)
        ]
    )
    assert all(x["feasible"] == x["n"] for x in r)
    assert [x["n"] for x in r if x["support"] == "unseen" and x["kind"] == "exact"] == [
        1
    ]
