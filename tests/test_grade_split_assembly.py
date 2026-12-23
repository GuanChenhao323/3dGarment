from experiments.structure import grade_split_assembly as g


def test_no_backfill_and_any_single_hit():
    blocks = [[1, 2, 3, 4], [5], [], [6, 7]]
    assert list(g.slices("x", blocks)) == [
        ("x4x1", 4, [1, 5, 6]),
        ("x2x2", 4, [1, 2, 5]),
        ("x1x4", 4, [1, 2, 3, 4]),
        ("x4x4", 16, [1, 2, 3, 4, 5, 6, 7]),
    ]
    a = dict.fromkeys(g.METRICS, 0)
    summary = g.summarize([a, {**a, "graph": 1}], 4, 0)
    assert summary["graph"] == summary["short"] == 1
    assert summary["first_graph"] == summary["exact"] == 0
    assert g.summarize([], 4, 1)["returned"] == 0


def test_advance_requires_preservation_and_control():
    names = [
        "flat16",
        "joint4x4",
        "star4x4",
        "reserve4x4",
        "joint4x1",
        "star4x1",
        "shift4x1",
    ]
    full = {m: {"graph": 90, "exact": 80, "amount": 40, "cap": 0} for m in names}
    novel = {m: {"graph": 4, "exact": 2} for m in names}
    novel["star4x1"]["graph"] = 7
    novel["star4x4"]["exact"] = 5
    full["star4x4"]["amount"] = 35
    pool = {"recovered": 18, "lost_boundary": 35}
    assert g.gate(full, novel, pool) == {
        "graph": 1,
        "star": 1,
        "reserve": 0,
        "joint": 0,
        "recovery": 1,
    }
    novel["shift4x1"]["graph"] = 7
    full["star4x4"]["amount"] = 34
    pool["recovered"] = 17
    assert not any(g.gate(full, novel, pool).values())
