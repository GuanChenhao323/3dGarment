from paper.plot_closure_transfer import read


def test_graph_vote_reports():
    scores = read("graph_vote_scores")
    lookup = {(r["group"], r["arm"] + "_" + r["method"]): r for r in scores}
    assert len(lookup) == 24
    for group, n in (("all", 500), ("required", 338), ("unseen", 111), ("novel", 42)):
        for arm in ("first", "vote", "joint"):
            a, b = [lookup[group, arm + "_" + m] for m in ("late", "equal")]
            for f in ("n", "complete", "incidence", "oriented", "signed", "reached"):
                assert a[f] == b[f]
            assert int(a["n"]) == n
            assert int(a["signed_verified"]) - int(b["signed_verified"]) == int(
                a["gain"]
            ) - int(a["loss"])
            for r in (a, b):
                assert (
                    int(r["signed_joint"])
                    <= int(r["signed_verified"])
                    <= int(r["signed"])
                    <= int(r["complete"])
                    <= n
                )
                assert (
                    int(r["reached"])
                    <= int(r["signed"])
                    <= int(r["oriented"])
                    <= int(r["incidence"])
                )
    for r in read("graph_vote_pairs"):
        a, b = [lookup[r["group"], r[k]] for k in ("a", "b")]
        f = r["metric"]
        d = int(a[f]) - int(b[f])
        if f.endswith("_ppm"):
            assert abs(d / int(a["n"]) - int(r["diff_ppm"])) <= 1
        else:
            assert d == int(r["higher"]) - int(r["lower"])
    for r in read("graph_vote_transfer"):
        assert int(r["n"]) == sum(
            int(r[k])
            for k in (
                "generation",
                "order",
                "matching",
                "orientation",
                "verification",
                "verified",
            )
        )
        if r["group"] == "all":
            assert int(r["n"]) == {"vote": 30, "first": 8}[r["winner"]]
    assert len(read("graph_vote_gate")) == 2
