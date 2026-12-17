from types import SimpleNamespace

import pytest
from audit_native_flip import cache_path, conflict, native


@pytest.mark.parametrize(
    ("rev_a", "rev_b"), [(True, True), (True, False), (False, True), (False, False)]
)
def test_orientation_follows_panel_winding(rev_a, rev_b):
    p = SimpleNamespace(
        panels={
            k: SimpleNamespace(edges=[0, 1, 2], meta={"reversed": r})
            for k, r in (("a", rev_a), ("b", rev_b))
        }
    )
    st = [{"panel": "a", "edge": 0}, {"panel": "b", "edge": 0}]
    key = (("a", 2 if rev_a else 0), ("b", 2 if rev_b else 0))
    assert native([st], p)[key] == (rev_a == rev_b, 2)
    assert native([st + ["right_wrong"]], p)[key] == (rev_a != rev_b, 3)
    with pytest.raises(ValueError):
        native([st + ["invalid"]], p)


def test_parallel_and_path():
    assert conflict({(("a", 0), ("b", 0)): False, (("a", 1), ("b", 1)): True}) == 1
    with pytest.raises(ValueError):
        cache_path("garments_5000_0__a__../escape")
