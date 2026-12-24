from paper.plot_closure_transfer import read


def test_votes_and_entry_contact_totals():
    ballots = read("swept_pair_votes")
    assert [r["arm"] for r in ballots] == ["both", "sew"]
    for b in ballots:
        assert [
            int(b[k]) for k in ("n", "ee", "vf", "uncertain", "mixed", "other")
        ] == [6, 5, 0, 0, 0, 1]
    rows = read("swept_pair_types")
    assert sum(int(r["n"]) for r in rows) == 38
    for arm, survivors, new_ee in [("both", 9, 0), ("sew", 7, 4)]:
        sub = [r for r in rows if r["arm"] == arm]
        assert all(r["contact"] in ("ee", "vf") for r in sub)
        for tag, end in [("survived", "1"), ("resolved", "0")]:
            (prior,) = [
                r
                for r in read("directvt_pairs")
                if r["arm"] == arm and r["outcome"] == tag
            ]
            entry = [
                r for r in sub if r["terminal"] == end and r["response"] != "not_entry"
            ]
            assert sum(int(r["n"]) for r in entry) == int(prior["pairs"])
            assert sum(int(r["n"]) for r in entry if r["response"] != "none") == int(
                prior["direct"]
            )
            assert sum(
                int(r["n"]) for r in entry if r["response"] == "sufficient"
            ) == int(prior["isolated_clear"])
            if end == "1":
                assert (
                    sum(
                        int(r["n"])
                        for r in entry
                        if r["update"] == "integrate" and r["contact"] == "ee"
                    )
                    == survivors
                )
        new = [r for r in sub if r["response"] == "not_entry"]
        assert all(r["terminal"] == "1" and r["update"] == "vt" for r in new)
        assert sum(int(r["n"]) for r in new) == 5
        assert sum(int(r["n"]) for r in new if r["contact"] == "ee") == new_ee
