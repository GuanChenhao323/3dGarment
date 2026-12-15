import pytest
from compose_draft_amounts import combine


def test_replace_only_matched_roles_and_donors():
    source = [["gather", ["a", i], ["b", i], 1.4] for i in range(4)] + [
        ["ease", ["a", 4], ["b", 4], 0.05]
    ]
    base = [
        ["gather", ["a", 0], ["b", 0], 1.1],
        ["gather", ["a", 1], ["b", 1], 1.55],
        ["gather", ["b", 2], ["a", 2], 1.1],
        ["ease", ["a", 3], ["b", 3], 0.15],
        ["ease", ["a", 4], ["b", 4], 0.15],
    ]
    got = combine(source, list(reversed(base)))
    assert got["stats"] == {"ease": 1, "floor": 1, "variable": 1, "disagree": 2}
    v = got["candidates"]
    assert v["mixed"] == [base[0], *source[1:4], base[4]]
    assert v["median"] == [*base[:2], *source[2:4], base[4]]
    assert v["reader"] == source and v["procedure"] == base
    assert v["ease"] == source[:-1] + base[-1:]
    assert v["floor"] == base[:1] + source[1:]
    with pytest.raises(ValueError):
        combine(source[:-1], base)
