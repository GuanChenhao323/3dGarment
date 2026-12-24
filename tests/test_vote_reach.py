import pytest
from ordered_maps import bounds

from experiments.structure.vote_reach import transfer


def test_shared_mapping_and_donor():
    m = {("a", 0): ("s", 2), ("b", 1): ("t", 3)}
    truth = {(("s", 2), ("t", 3)): ("gather", ("t", 3), 1.5, 130)}
    links = [(("a", 0), ("b", 1), 1), (("c", 0), ("c", 1), 1)]
    assert transfer(m, links, truth) == [["gather", ("b", 1), ("a", 0), 1.5]]
    with pytest.raises(ValueError):
        transfer({}, links, truth)


def test_component_cannot_reuse_target():
    blocks = [[[[{"to": 0}], [{"to": 1}]], [[{"to": 0}], [{"to": 1}]]]]
    assert bounds(blocks, lambda m: [m["to"] == 0, True]) == [(0, 0), (1, 1)]


def test_individual_existence_does_not_imply_joint():
    blocks = [[[[{"j": 0}, {"j": 1}]]]]

    def options(m):
        a = m["j"] == 0
        b = not a
        return [a, b, a and b]

    assert bounds(blocks, options) == [(1, 0), (1, 0), (0, 0)]
