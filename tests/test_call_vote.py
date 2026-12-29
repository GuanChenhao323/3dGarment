from experiments.structure.call_vote import analyze, changes, simulate


def rows(x, y):
    return [
        {"truth": a, "pred": b, "pair": [i, i + 1], "missing": False}
        for i, (a, b) in enumerate(zip(x, y, strict=True))
    ]


def test_real_opportunity_and_tie():
    a = rows("aaa", "abb")
    assert analyze(a)["sibling"] == analyze(a)["other_pair"] == 2
    assert changes([a]) == (0, 1)
    assert changes([a[:2]]) == (0, 0)
    assert changes([rows("aaa", "aab")]) == (1, 0)
    assert analyze(rows("aaa", "bbb"))["unanimous"] == 3
    assert analyze(rows("aaa", "bbc"))["split_wrong"] == 3
    assert analyze(rows("aab", "abb"))["mixed_errors"] == 1


def test_partition_replay():
    g = [rows("aaaa", "aaab"), rows("bbb", "baa")]
    records = simulate(g, 456)
    assert len(records) == 200 and records == simulate(g, 456)
    assert all(0 <= a <= 3 and 0 <= b <= 4 for a, b in records)
    assert simulate([g[0]], 456) == [[1, 0]] * 200
