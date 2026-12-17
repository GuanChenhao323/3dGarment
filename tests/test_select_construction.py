from unittest.mock import patch

import pytest
from select_construction import SETS, fallback, select


def test_priority():
    flags = {k: {"eligible": 0} for k in SETS["all"]}
    assert fallback(SETS["all"], flags) == "no_ease"
    flags["uniform"]["eligible"] = 1
    flags["equal_start"]["eligible"] = 1
    assert fallback(SETS["all"], flags) == "equal_start"
    assert fallback(SETS["ease"], flags) == "uniform"
    flags["no_ease"]["eligible"] = 1
    assert fallback(SETS["all"], flags) == "no_ease"


def test_unique_execution_and_rules():
    block = {
        "owners": {k: k for k in SETS["all"]},
        "entries": {
            k: {"drawing": {}, "solution": {}, "rules": [0]} for k in SETS["all"]
        },
    }
    with patch("select_construction.status", return_value={"eligible": 1}) as m:
        assert select(block, block)["unique"] == m.call_count == 1
        block["entries"]["frequency"]["rules"] = [1]
        with pytest.raises(ValueError, match="program"):
            select(block, block)
