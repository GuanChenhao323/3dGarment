import maximize_gather_subset as m
import pytest


def test_largest():
    yes = {"inside": 1, "clean": 1}
    no = {"inside": 0, "clean": 0}
    data = {1: yes, 2: yes, 3: yes, 4: no}

    def check(k):
        return {(1, 2): no, (1, 3): {"inside": 1, "clean": 0}, (2, 3): yes}.get(k, no)

    v = m.maximum([1, 2, 3, 4], data, no, check)
    assert v == {"keep": [2, 3], "clean": 1, "tried": 4}
    assert m.maximum([4], {4: no}, no, check)["keep"] == []
    with pytest.raises(ValueError):
        m.maximum([1, 2, 3, 4], data, yes, check)
    r = m.summary([dict(n=4, inside=3, **v)])[0]
    assert r["partial"] == 1 and r["maximum"] == 2 and r["inside"] == 3
