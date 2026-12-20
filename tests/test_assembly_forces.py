from collections import Counter
from dataclasses import dataclass

import numpy as np
from check_assembly_forces import decision, disable, metrics


def test_disable_without_editing_nodes():
    @dataclass
    class Example:
        sew_idx: np.ndarray
        node: np.ndarray

    base = Example(np.array([[0, 1]]), np.array([0, 0, 1]))
    ctl = disable(base)
    assert ctl.node is base.node and len(base.sew_idx) == 1
    assert ctl.sew_idx.shape == (0, 2)


def test_forces():
    for s, k in [
        ((1, 0, 1, 0), "body"),
        ((1, 1, 0, 0), "sewing"),
        ((1, 0, 0, 0), "interaction"),
        ((0, 0, 0, 1), "internal"),
    ]:
        g = decision(Counter({s: 4, (1, 1, 1, 1): 2}))
        assert sum(g.values()) == g[k] == 1
    assert not any(decision(Counter({(1, 0, 1, 0): 3, (1, 1, 0, 0): 3})).values())


def test_no_hit_is_not_an_early_hit():
    controls = [
        {"frame": i, "remote": 0, "same": 0, "across": 0, "gap_um": 500}
        for i in range(40)
    ]
    assert metrics(controls)["first"] is None
    controls[0].update(remote=1, across=1)
    r = metrics(controls)
    assert (
        r["first"] == 0
        and r["any"] == r["across"] == r["affected"] == 1
        and r["gap"] == 0.5
    )
