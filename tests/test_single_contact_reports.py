from tests.test_plan_evidence_tables import read


def test_replay_and_loop_relaxation():
    results = read("single_contact")
    assert len(results) == 6
    for before in read("seam_subdivision"):
        if before["bucket"] != "total":
            continue
        a, b = [
            next(
                v
                for v in results
                if v["group"] == before["group"] and v["mode"] == mode
            )
            for mode in ("full", "plain")
        ]
        for v in (a, b):
            assert v["n"] == before["n"] and v["joint"] == before["joint"]
            assert (
                v["correct"] == before["contact"]
                and v["roster"] == before["n"] - before["panels"]
            )
            assert v["one"] == sum(
                v[k] for k in ("missing", "extra", "pivot", "replace")
            )
            assert v["n"] == sum(
                v[k] for k in ("roster", "correct", "equal", "one", "multiple")
            )
        assert a["equal"] == 0 and a["multiple"] >= b["multiple"]
        if before["group"] == "novel":
            assert (
                a["roster"],
                a["correct"],
                a["missing"],
                a["one"],
                a["multiple"],
            ) == (18, 10, 2, 2, 12)
            assert (b["equal"], b["missing"], b["one"], b["multiple"]) == (2, 2, 2, 10)
