"""The panel controls may constrain one assignment without knowing any edge map."""

import numpy as np
import pytest

from experiments.structure import novel_panel_slots as slots
from experiments.structure import novel_realization_stats as stats


def test_restriction():
    pred = {"p": (3, 1), "q": (3, 2), "r": (4, 2), "s": (4, 2)}
    target = {k.upper(): v for k, v in pred.items()}
    mapping = {k: k.upper() for k in pred}
    c = np.array([[6, 1, 0, 20], [1, 6, 20, 0], [0, 20, 4, 1], [20, 0, 1, 4]])
    assignments = []
    for m in slots.MODES:
        pairs = slots.restriction(c, pred, target, mapping, m)
        assignments.append("".join(b for _, b, _ in pairs))
    assert assignments == ["RSPQ", "QPSR", "PQSR", "PQRS"]
    with pytest.raises(ValueError):
        slots.restriction(c, pred, target, dict.fromkeys(pred, "P"), "slot")


def test_invalid_and_partial_do_not_pass():
    z = dict.fromkeys(
        (*stats.old.COUNTS, "peak_um", "joint", "full_rule", "self_pass", "directed"), 0
    )
    z["generation_rejected"] = 1
    assert stats.cause(z) == "invalid"
    z.update(valid=1, generation_rejected=0, t2=1)
    assert stats.cause(z) == "incomplete"
    z.update(complete=1, directed=1)
    assert stats.cause(z) == "program"
    z.update(full_rule=1, t1_fail=1)
    assert stats.cause(z) == "cut"
    z.update(t1_fail=0, directed=0)
    assert stats.cause(z) == "length"
    z.update(peak_um=10001)
    with pytest.raises(ValueError):
        stats.cause(z)
