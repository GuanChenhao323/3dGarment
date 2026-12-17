from full_incidence import graph, outcome, signature_key, support


def test_loops_have_same_degree_as_parallel_links():
    sizes = dict.fromkeys(range(3), 3)
    a = sizes, [((0, 0), (1, 0), 0), ((0, 1), (1, 1), 1)]
    b = sizes, [((0, 0), (0, 1), 1), ((1, 0), (1, 1), 0)]
    bank = {signature_key(a): [graph(a)]}
    assert signature_key(a) == signature_key(b) == (0, 2, 2)
    assert support(a, bank, {3}, {(3, 2)}) == "seen"
    assert support(b, bank, {3}, {(3, 2)}) == "incidence"
    assert outcome(a, b) == "multiplicity"
    assert support((sizes, b[1][:1]), bank, {3}, {(3, 2)}) == "counts"
    assert support(({0: 3, 1: 3}, b[1]), bank, {3}, {(3, 2)}) == "panels"
