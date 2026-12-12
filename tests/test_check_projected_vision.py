import json

import pytest
from check_projected_vision import compare


def test_projected_validation_uses_shifted_queries():
    keys = [(i, i, i) for i in range(8)]
    ids = [list(range(i, 8)) + list(range(i)) for i in range(8)]
    control = {"cells": ids, "spatial": ids}
    s, e = compare(keys, keys, control, ids)
    assert [r["exact"] for r in s] == [8, 8, 8, 0]
    assert all(r["exact8"] == 8 for r in s)
    assert json.loads(json.dumps(s)) == s
    assert len(e) == 18
    with pytest.raises(ValueError):
        compare(keys, keys, control, ids[:-1])
