import numpy as np
import pytest
from audit_stitch_risk_loss import costs, explicit, label, tokens, utility
from decode_boundary_bundles import Decoder


def test_reversed_donor():
    x, y = ("x", 0), ("x", 1)
    spec = ({"x": 2}, [(y, x, 1)])
    target = tokens(spec, truth={(x, y): ("gather", x, 1.10, 12)})
    assert tokens(spec, ops=[["gather", 1, 1.10]]) == target
    opposite = tokens(spec, ops=[["gather", 0, 1.10]])
    assert costs(opposite, target) == {
        "panel": 0,
        "edges": 0,
        "commands": 2,
        "signed": 0,
        "typed": 1,
    }
    assert costs(tokens(({}, [])), target)["typed"] == 3
    assert label("gather", x, 1.2) == (3, x)
    with pytest.raises(ValueError):
        tokens((spec[0], spec[1] * 2), ops=[0, 0])


def test_enumeration():
    keys = [("x",), ("x", "x")]
    vocab = [
        [(), (1, 1, 1, 1), (1, 1, 0, 0)],
        [(), ((0, 1, 0),), ((0, 1, 2), (2, 3, 0))],
    ]
    m = {
        "bank": [
            [],
            [],
            [],
            [],
            [([3], [0.1], 4), ([1], [0.1], 6)],
            [([4, 0], [0.1, 0], 7)],
        ]
    }
    raw = np.log([0.25, 0.4, 0.35, 0.1, 0.15, 0.25, 0.5])
    d = explicit(Decoder(keys, vocab), m, raw)
    a, b = ("x", 0), ("x", 1)
    assert d[1][a, b, 0] == pytest.approx(0.9)
    assert d[2][a, b, 0, (2, a)] == pytest.approx(0.65)
    z = tokens(({"x": 4}, [(a, b, 0)]), ops=[["gather", 0, 1.1]])
    assert utility(z, d) == pytest.approx({"signed": 1.90, "typed": 1.65})
    with pytest.raises(ValueError):
        explicit(Decoder(keys, vocab), m, np.append(raw, 0))
