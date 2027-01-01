from collections import Counter

from experiments.structure.explain_forced_panel_groups import compare


def test_separate_stale_and_new_multiplicity_errors():
    expected = Counter({("a", "a"): 1, ("a", "b"): 2, ("c", "c"): 2, ("c", "d"): 1})
    old = Counter({("c", "c"): 1, ("c", "d"): 1})
    new = Counter({("a", "b"): 1, ("c", "c"): 1, ("c", "d"): 3})
    c = compare({"a"}, expected, old, new)
    assert c["inside"] == c["crossing"] == c["unchanged"] == 1
    assert c["elsewhere"] == 3 and c["introduced"] == 2
    assert c["lost"] == 3 and c["extra"] == 2
    assert c["loops"] == 2 and c["distinct"] == 3
