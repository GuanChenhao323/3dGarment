import pytest

pytest.importorskip("torch")
from plain_shared_lengths import bind
from solve_shared_lengths import control


def test_bind():
    old = {
        "rank": 4,
        "unseen": 1,
        "source": "hash",
        "plain": {"raw": 1},
        "paths": {"trace": {"oracle": [1]}},
    }
    c = bind(old, 4, 1, "hash")
    assert c["legal"]["program"] == old["plain"]
    assert control(c) == old["paths"]["trace"]
    for values in ((3, 1, "hash"), (4, 0, "hash"), (4, 1, "other")):
        with pytest.raises(ValueError):
            bind(old, *values)
