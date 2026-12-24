import numpy as np
import pytest

from experiments.structure import closure_lookup_location as s


def test_commands():
    c = [0, ["gather", 1, 1.3]]
    rules = {
        "late": c,
        "equal10": [0, 0],
        "fixed": [0, ["gather", 1, 1.1]],
        "local": [0, 0],
    }
    assert s.commands(c, rules)["fixed"][1][1:] == [1, 1.1]
    with pytest.raises(ValueError, match="Stale"):
        s.commands(c, {**rules, "fixed": c})


def test_eight_cells():
    x = np.arange(8)
    p, e, c = [(x & j) > 0 for j in [1, 2, 4]]
    v = s.contrast(p, e, c)
    assert v["gain"] == v["loss"] == 2
    for k in ("reproduced", "extra", "restored", "lost_common"):
        assert v[k] == 1


def test_both_comparisons_required():
    data = [
        {"group": "all", "mm": 20, "control": k, "gain": 2, "loss": 1, "cluster_lo": 1}
        for k in s.CONTROLS
    ]
    assert s.decision(data)
    with pytest.raises(ValueError):
        s.decision(data[:1])
    data[1]["cluster_lo"] = 0
    assert not s.decision(data)
