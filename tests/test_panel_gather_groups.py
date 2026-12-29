from experiments.structure.panel_gather_groups import assess, partitions


def test_split_panel_roles_and_stars():
    p = partitions([(1, 2), (1, 3), (1, 3), (2, 4), (3, 4)])
    assert p["small"] == p["component"] == [[0, 1, 2], [3, 4]]
    assert len(p["pair"]) == 4 and len(p["donor"]) == len(p["receiver"]) == 3
    q = partitions([(1, 2), (1, 3), (2, 3)])
    assert q["small"] == q["donor"] == [[0, 1], [2]]
    assert q["component"] == [[0, 1, 2]]
    assert not any(partitions([]).values())


def test_protect_and_offset():
    rows = [(1.5, 200, 1.5, 1), (2.0, 200, 2.1, 0)]
    a, _ = assess([[0, 1]], rows, False, True)
    assert a["collateral"] and not a["miss_conflict"] and not a["full"]
    rows = [(1.5, 200, 1.65, 0), (2.0, 200, 2.2, 0)]
    a, _ = assess([[0, 1]], rows, False, True)
    b, _ = assess([[0, 1]], rows, True, True)
    assert a["miss_conflict"] and b["full"]
    assert assess([], [], True, False)[0]["full"] == 0
    assert assess([], [], True, True)[0]["full"] == 1
