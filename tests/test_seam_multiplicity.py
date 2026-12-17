from seam_multiplicity import adjacency, classify, decision


def make(loops, edges):
    parts = dict.fromkeys(range(4), 12)
    a = [((i, 0), (i, 1), 0) for i in loops]
    for i, j in edges:
        a.append(((i, 0), (j, 1), 0))
    return adjacency((parts, a))


def test_nested_graphs():
    x = [(0, 1), (1, 2)]
    g = make([0], x)
    assert classify(g, make([2], x)) == "correct"
    assert classify(g, make([1], x)) == "loops"
    assert classify(g, make([0], [*x, (1, 2)])) == "parallel"
    assert classify(g, make([1], [*x, (1, 2)])) == "both"
    assert classify(g, make([0], [(0, 1), (2, 3)])) == "neighbors"


def test_different_bijections():
    x = [(0, 1), (1, 2), (1, 2)]
    assert classify(make([0], x), make([2], x)) == "either"


def test_same_count_denominator():
    counts = {
        "loops": 1,
        "parallel": 3,
        "either": 1,
        "both": 0,
        "neighbors": 3,
        "panels": 100,
    }
    assert decision(counts)["next"] == "multiplicity"
    counts["neighbors"] = 4
    assert decision(counts)["next"] == "presence"
