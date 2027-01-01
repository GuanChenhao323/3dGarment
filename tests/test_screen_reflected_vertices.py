from experiments.structure.screen_reflected_vertices import identify


def test_missing_and_reversed_and_wrong_panel_pairs():
    truth = {("a", "b"), ("c", "d")}
    links = [(1, 2), (3, 4), (5, 6)]
    lookup = {1: "b", 2: "a", 3: "d", 4: "e", 5: "c"}
    result = identify(links, lookup, truth)
    assert result["hit"] == result["miss"] == result["unmapped"] == 1
    assert result["extra"] == 2
    assert identify([], {}, truth)["miss"] == 2
