from paper.plot_closure_transfer import read


def test_assignment_partition_and_pinning():
    data = {(r["group"], r["arm"]): r for r in read("timing_assignment")}
    original = {(r["group"], r["arm"]): r for r in read("timing_rematch")}
    cross = read("timing_assignment_pairs")
    assert len(data) == 8 and data["lost", "full"]["complete"] == "0"
    for (g, k), r in data.items():
        labels = ("panel", "edge", "both", "tied", "limited", "complete")
        assert int(r["n"]) == sum(int(r[f]) for f in labels)
        assert int(r["pinned"]) - int(r["complete"]) == int(r["gains"]) - int(
            r["losses"]
        )
        for f in labels:
            assert int(r[f]) == sum(
                int(x["designs"]) for x in cross if x["group"] == g and x[k] == f
            )
        if g != "lost":
            assert r["complete"] == original[g, k]["complete"]
        for f in ("panel", "edge"):
            assert int(r[f + "_large"]) <= int(r[f]) + int(r["both"])
