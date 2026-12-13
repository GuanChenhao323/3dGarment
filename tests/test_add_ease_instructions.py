import hashlib
import math

import pytest
from action_lookup import addresses
from add_ease_instructions import attach, fit, infer, role
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN


def test_role_is_involutive():
    for k in range(3):
        for bit in range(2):
            assert role(role(k, bit), bit) == k
    with pytest.raises(ValueError):
        role(3, 1)


def test_keep_gather():
    g = ["gather", 0, 1.4]
    e = ["ease", 1, 0.05]
    assert attach([g, 0, 0], [e, 0, e]) == [g, 0, e]


def test_renaming_of_donor():
    t = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    key, _, _ = addresses(t)
    y = [(1, math.log1p(0.04))] + [(0, 0.0)] * 7
    tables = fit([(t, y)])
    proof = {"stream": hashlib.sha256(key).hexdigest(), "n": 1}
    for side in [0, 1]:
        other = [OPEN + side * 2, *t[1:]]
        _, [r] = infer(tables, other, proof)
        assert r[:2] == ["ease", side]
        assert r[2] == pytest.approx(0.04)
