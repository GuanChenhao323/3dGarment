from experiments.structure import gather_mixtures as g


def test_pick_blend_and_outside():
    assert g.alternatives(1.5, 18.0, [1.25, 1.75]) == {
        "free": 1.5,
        "select": 1.25,
        "blend": 1.5,
    }
    assert g.alternatives(1.5, 19.0, [1.25, 1.75]) == {"free": 1.5, "blend": 1.5}
    assert g.alternatives(2.0, 100.0, [1.25, 1.75]) == {"free": 2.0}
    assert g.alternatives(2.0, 0.0, [1.25, 1.75]) == {
        "free": 2.0,
        "select": 1.75,
        "blend": 1.75,
    }


def test_ease_is_not_relaxed():
    a, b = ("a", 0), ("b", 0)
    key = ("s", "t", 1, 0)
    cand = ("s", (), 0, {}, {(a, b): ((*key, 0), 0)})
    original = {m: [["ease", 0, 0.1]] for m in g.READERS}
    for length, expected in [(10.0, True), (200.0, False)]:
        gold = ({}, {a: (b, 0, ("ease", True, 0.2, length))})
        menus, _ = g.menus({"a": [cand]}, gold, {key: 0}, original)
        assert all(bool(v["a"]) == expected for v in menus.values())


def test_only_aligned_unique_hits():
    a, b = ("a", 0), ("b", 0)
    gold = ({}, {a: (b, 0, ("gather", True, 1.5, 200.0))})
    cmd = {m: [["gather", 0, 1.75]] for m in g.src.ARMS}
    cmd["shift"] = cmd["point"] = [["gather", 0, 1.5]]
    counts, check = g.local_counts(cmd, gold, [(0, (a, b), 200.0)])
    assert counts["union"] == counts["point"] == 1 and counts["shared"] == 0
    assert dict(check) == {"point": 1}


def test_half_gap_and_both_layouts():
    a = {"original": 60, "direct": 75, "select": 85, "blend": 90, "free": 110}
    assert g.gate(a, a) == "select"
    b = {**a, "select": 84}
    assert g.gate(a, b) == "blend"
    assert g.gate(a, {**b, "blend": 84}) == "neither"
    assert g.gate({**a, "free": 111}, a) == "blend"
