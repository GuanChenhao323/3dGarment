import pytest
import torch
from construct_bundle_consensus import choices, group, medoid, orient, ratio, rotated


def test_whole_signature_without_order():
    sizes = {"p": 3, "q": 2}
    a = (("p", 0), ("q", 0))
    b = (("p", 1), ("q", 1))
    assert group(sizes, [a, b]).keys() == group(sizes, [b, a[::-1]]).keys()
    assert group(sizes, [a, b]).keys() != group(sizes, [a]).keys()
    assert group(sizes, [a, b]).keys() != group({**sizes, "p": 4}, [a, b]).keys()
    assert len(group(sizes, [(("p", 0), ("p", 1))])) == 1
    with pytest.raises(ValueError):
        group(sizes, [a, a])


def test_orientation():
    assert orient(ratio(200, 100), True) == ["gather", 1, 2]
    assert ratio(100, 310) == ["gather", 1, 3]
    assert ratio(107, 100) == 0
    assert orient(["ease", 0, 0.08], True) == 0
    with pytest.raises(ValueError):
        ratio(0, 3)


def test_whole_choice_and_tie():
    assert medoid([[1], [1], [2]]) == 0
    assert medoid([[2, 1], [4, 4], [2, 2]]) == 2
    assert medoid([[1], [3], [3]]) == 1
    assert rotated([{"a": 1, "b": 1}, None, {"a": 8}, {"a": 7}]) == {
        (0, "a"): 2,
        (2, "a"): 3,
        (3, "a"): 0,
    }


def test_rotated_support_and_donor():
    a = (("a", 1), ("b", 0))
    g = group({"a": 2, "b": 3}, [a[::-1]])
    k = next(iter(g))
    r = ["gather", 0, 2]
    aux = {"program": [{k: {a: (r, 0)}}, {k: {a: (0, r)}}], "geometry": [None, None]}
    start = {"separate": [0], "no_ease": [["gather", 1, 2]]}
    codes, info = choices(
        0, torch.tensor([[50.0, 50.0]]), g, start, aux, rotated(aux["program"])
    )
    assert codes["program"] == codes["single"] == start["no_ease"]
    assert codes["measured"] == codes["rotated"] == codes["geometry"] == [0]
    assert info[0]["rotation"] == 2
    codes, _ = choices(0, torch.tensor([[50.0, 50.0]]), g, start, aux, {})
    assert codes["program"] == codes["rotated"] == [0]
