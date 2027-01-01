import numpy as np

from experiments.structure.reflection_information import (
    build,
    messages,
    require,
    satisfied,
)
from tests.test_reflection_decoder import example


def test_identity_information_does_not_reveal_counts():
    rules = (("a", "b", 3), ("a", "b", 4), ("c", "d", 3))
    x, y = (messages(rules, (r,)) for r in rules[:2])
    assert x["roster"] == y["roster"] == ("a", "b")
    assert x["shared"] == y["shared"] == rules[:2]
    assert x["count"] != y["count"]
    assert satisfied(({"a": 3, "b": 4}, []), "roster", x["roster"])
    assert not satisfied(({"a": 3, "b": 4}, []), "shared", x["shared"])
    assert satisfied(({"a": 4, "b": 4}, []), "shared", x["shared"])
    assert not satisfied(({"a": 4, "b": 4}, []), "count", x["count"])


def test_disclosure_enforces_expensive_mirror_even_if_parents_cheaper():
    search, rules = example()
    rules = tuple(rules)
    fine = np.array([0.0, 5.0] * 6 + [14.0])
    for m, info in messages(rules, rules).items():
        ids, err = require(build(search, m, info), fine, 0.0)
        assert not err and ids[-1] == 11 + int(m == "coupled")
        assert ids[:5].tolist() == [1, 3, 5, 7, 9]
