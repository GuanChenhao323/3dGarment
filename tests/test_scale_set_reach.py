import math

from experiments.structure.grade_scale_sets import covers


def test_one_number_required_for_parallel_gathers():
    logs = [math.log(1.25), math.log(1.25)]
    bank = [[([5, 5], logs, 2)]]
    links = [("a", 0, 0, 0), ("b", 0, 0, 1)]
    grids = {(0, 0): ({0, 1}, [math.log(1.25), math.log(1.6)])}
    one = ("gather", True, 1.25, 300)
    two = ("gather", True, 1.6, 300)
    assert covers(links, bank, grids, {"a": one, "b": one})
    assert covers(links, bank, grids, {"a": two, "b": two})
    assert not covers(links, bank, grids, {"a": one, "b": two})
    assert not covers(links, bank, grids, {"a": one, "b": ("gather", False, 1.25, 300)})
