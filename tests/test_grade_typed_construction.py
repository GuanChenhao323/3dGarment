from copy import deepcopy

import pytest
from grade_typed_construction import ARMS, TIMING, validate


def test_prohibit_late_rule_or_geometry_changes():
    pred = {
        "owners": {k: k for k in ARMS},
        "entries": {
            k: {
                "rules": [1] if k in TIMING else [0],
                "drawing": k.removesuffix("_start"),
                "goal": [k.removesuffix("_start")],
            }
            for k in ARMS
        },
    }
    old = deepcopy(pred)
    t = {"rules": {"typed": [1], "mode": [0]}}
    validate(pred, old, t)
    for k, s in (
        ("early", "rules"),
        ("no_ease", "rules"),
        ("mode", "rules"),
        ("equal_start", "goal"),
        ("separate_start", "drawing"),
        ("equal", "drawing"),
    ):
        bad = deepcopy(pred)
        bad["entries"][k][s] = None
        with pytest.raises(ValueError):
            validate(bad, old, t)
