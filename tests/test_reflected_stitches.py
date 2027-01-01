from experiments.structure.reflected_stitches import actions, reflection


def test_edge_index_and_directed_side():
    sizes = dict.fromkeys("abcd", 5)
    pairs = [("a", "d"), ("b", "c")]
    r = reflection(sizes, pairs)
    assert r["a", 0] == ("d", 4) and all(r[r[e]] == e for e in r)
    x = (("a", 0), ("b", 1), 1, ["gather", 0, 1.25])
    y = (("c", 3), ("d", 4), 1, ["gather", 1, 1.25])
    arms, abstain = actions(sizes, [x], pairs)
    assert (
        not abstain
        and arms["add"] == [x, y]
        and arms["drop"] == []
        and arms["exchange"] == [y]
    )
    whole, _ = actions(sizes, [x, y], pairs)
    assert all(a == [x, y] for a in whole.values())


def test_external_mate_protects_occupied_stitches():
    sizes = dict.fromkeys("abc", 3)
    r = [(("a", 0), ("a", 1), 0, 0), (("b", 2), ("c", 0), 1, 0)]
    arms, abstain = actions(sizes, r, [("a", "b")])
    assert abstain and all(v == r for v in arms.values())


def test_internal_conflict_is_reflected_without_collision():
    sizes = dict.fromkeys("ab", 4)
    links = [("a", "b")]
    r = [(("a", 0), ("a", 1), 0, 0), (("b", 2), ("b", 1), 1, 0)]
    arms, abstain = actions(sizes, r, links)
    assert not abstain
    assert len(arms["add"]) == len(arms["drop"]) == 2
    assert actions(sizes, arms["exchange"], links)[0]["exchange"] == arms["original"]
