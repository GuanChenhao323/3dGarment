import pytest
import torch
from draw_design_pool import ARMS, prior_entry, redraw_all, require_identical


def test_replay():
    x = torch.nn.Linear(1, 1)
    require_identical(x, x)
    with pytest.raises(ValueError):
        require_identical(x, torch.nn.Linear(1, 1))


def test_only_frozen_branches():
    old = {"independent": {"drawing": {"status": "limit"}}, "rules": {}}
    assert prior_entry({"use": {"sum": "prefix"}}, old) == ({"status": "limit"}, [])
    with pytest.raises(ValueError):
        prior_entry({"use": {"sum": "mean"}}, old)


def test_no_path_is_preserved():
    x = redraw_all(None, None, None, None, None, {"status": "limit"})
    assert set(x) == set(ARMS) and all(y["status"] == "limit" for y in x.values())
