from experiments.structure import assemble_late as a


def test_late_select_changes_only_for_strict_gain():
    def option(p, k):
        return ((0, p, 1, 0, k),)

    left = {"a": option("b", 1), "b": option("a", 1)}
    right = {"a": option("b", 2), "b": option("a", 2)}
    scores = {
        ("a", left["a"]): 2,
        ("b", left["b"]): 0,
        ("a", right["a"]): 0,
        ("b", right["b"]): 2,
    }
    assert a.select([left, right], scores, True)[0] == left
    choice, z = a.select([left, right], scores, False)
    assert choice == {"a": left["a"], "b": right["b"]} and z["gain"] == 2
    assert a.select([left, right], scores, False, 1)[1]["limit"]
