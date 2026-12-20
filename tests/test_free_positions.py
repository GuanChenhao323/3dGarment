from collections import Counter

import numpy as np
import pytest
from anonymous_pattern import plan
from boundary_bundles import compile_actions

from experiments.structure.free_positions import choose, layout, named, ranked, rebind


def test_remap_skips_and_reversed_donor():
    actions = compile_actions(
        {
            ("p",): (1, 1, 1),
            ("q",): (1, 0, 0),
            ("p", "p"): ((0, 2, 1),),
            ("p", "q"): ((1, 0, 2),),
        }
    )
    p = {
        "actions": actions,
        "slots": ["p", "q"],
        "stitches": plan(actions)[1],
        "operations": [0, ["gather", 0, 1.25]],
    }
    m = {"p": (0, 1, 0, 1, 1), "q": (0, 1, 0)}
    q = rebind(p, m)
    assert named(q)[0] == {"p": 5, "q": 3}
    assert ranked(named(q)) == ranked(named(p))
    assert list(layout(named(p), p["operations"]))[1][2] == (3,)
    assert q["operations"] == p["operations"]
    with pytest.raises(ValueError):
        rebind(p, {"p": (1, 1, 1, 1), "q": (1, 0, 0)})


def test_backoff_is_exact_and_preserves_ties():
    a, b = (1, 0, 0), (0, 1, 0)
    u = (("p", 1),)
    hist = {
        "degree": {("x", 1): Counter({a: 2, b: 2})},
        "partners": {},
        "roles": {("x", u, (0,)): Counter({a: 1})},
        "shuffled": {},
    }
    z, miss = choose(hist, "x", u, (0,), b, np.zeros((3, 3)))
    assert not miss and z["partners"] == z["degree"] == z["shuffled"] == b
    assert z["roles"] == z["visual"] == a
