from experiments.structure.incident_errors import profile


def test_disconnected_and_incident_mistakes():
    a, b, c, d = [(x, 0) for x in "abcd"]
    pairs = [(a, b), (("a", 1), ("b", 1)), (("b", 2), c), (("c", 1), d)]
    seams = [(*p, 0) for p in pairs]
    bad = [(*p, "gather", "ease") for p in pairs]
    z = profile(seams, bad, 1)
    assert (z["pairs"], z["common"], z["connected"], z["parallel"], z["single"]) == (
        3,
        0,
        1,
        2,
        2,
    )
    assert profile(seams, bad[:3], 0)["common"] == 1
    assert profile(seams, bad[:2], 0)["one_pair"] == 1
    assert not profile(seams, [bad[0], bad[3]], 0)["connected"]
    assert profile(seams, [], 0)["full"] == 1
