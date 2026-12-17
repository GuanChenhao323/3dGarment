from unittest.mock import patch

import pytest
from rematch_supported import BASE, NEW, check_pilot, owners


def test_reuse_needs_both_drawings_and_all_instructions():
    items = {
        k: {"drawing": 1, "rules": 2, "solution": 3, "goal": k} for k in (*BASE, *NEW)
    }
    for k, field in zip(NEW, ["drawing", "solution", "rules", "goal"], strict=True):
        items[k][field] = 4
    a = owners(items)
    assert a["no_ease"] == a["uniform"] == "early"
    assert all(a[k] == k for k in NEW[:3])


def test_repeat_checks_proof():
    items = {k: {"drawing": 1, "rules": 2, "solution": 3} for k in (*BASE, *NEW)}
    old = {"scores": {k: 1 for k in BASE}, "proof": {"early": 1, "no_ease": 2}}
    with (
        patch("rematch_supported.assess", return_value={"score": 1, "proof": 1}) as m,
        pytest.raises(ValueError, match="drift"),
    ):
        check_pilot(items, None, None, None, old)
    assert m.call_count == 1
