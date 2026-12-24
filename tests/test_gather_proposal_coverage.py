from experiments.structure.gather_proposal_coverage import dc, gate, levels


def test_structural_witness():
    s = {"a": 3, "b": 3, "c": 3}
    a, b, c, d = ("a", 0), ("b", 0), ("a", 1), ("c", 0)
    data = (s, [(a, b, 0), (c, d, 1)])
    truth = dc.annotated(
        data, truth={(a, b): ("gather", a, 1.5, 120.0), (c, d): ("ease", c, 4.0, 120.0)}
    )

    def check(p, q):
        return levels(dc.annotated(data, ops=[p, q]), truth)[1]

    v = ["gather", 0, 1.5]
    assert check(0, 0)["order"] and not check(0, 0)["count"]
    assert check(0, v)["count"] and not check(0, v)["sites"]
    assert check(v, 0)["amounts"] and not check(v, 0)["program"]
    reverse = check(["gather", 1, 1.5], 0)
    assert reverse["sites"] and not reverse["donors"]
    miss = check(["gather", 0, 1.7], 0)
    assert miss["donors"] and not miss["amounts"]


def test_criteria():
    t = {"new_donors": 10, "new_order": 30, "no_count": 2, "misplaced": 1}
    u = {"new_donors": 1}
    assert gate(t, u)["draw"] == 1 and gate(t, u)["priority"] == "count"
    for k, v in (("new_donors", 9), ("new_order", 31)):
        assert gate({**t, k: v}, u)["draw"] == 0
    assert gate(t, {"new_donors": 0})["draw"] == 0
