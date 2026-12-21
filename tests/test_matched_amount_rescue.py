from experiments.structure.matched_amount_rescue import correct


def test_replace_only_failed():
    a, b = ("p", 1), ("r", 2)
    links = [{"source": "gt_match", "gt": [a, b]}]
    x = [["gather", a, b, 1.2]]
    y = [["gather", a, b, 1.4]]
    table = {(a, b): ("gather", a, 1.4, 100.0)}
    assert correct(x, x, links, table) == (y, [(0, "gather", True)])
    assert correct(x, y, links, table) == (y, [(0, "gather", False)])
    table[a, b] = ("gather", a, 1.21, 100.0)
    assert correct(x, x, links, table) == (x, [])
    assert x[0][-1] == 1.2
