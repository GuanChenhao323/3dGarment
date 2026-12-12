import pytest

pytest.importorskip("torch")
from score_screened import choose_source


def test_reuse_requires_same_rules_and_geometry():
    a = {"draw": 1, "rules": 1}
    b = {"draw": 2, "rules": 1}
    obj = {"whole": a, "mixed": b}
    assert choose_source(obj, obj) == "mixed"
    assert choose_source(obj, {"whole": a, "mixed": a}) == "whole"
    assert (
        choose_source(obj, {"whole": a, "mixed": {"draw": 2, "rules": 2}}) == "changed"
    )
    with pytest.raises(ValueError):
        choose_source(obj, {"whole": b, "mixed": a})
