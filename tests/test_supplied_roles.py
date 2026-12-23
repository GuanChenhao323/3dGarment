import pytest

from experiments.structure import predict_supplied_roles as s


def test_layout_masks_geometry():
    g = {
        "meta": {},
        "panels": [{"name": "a", "verts": [0, 1], "edges": [["Q"], ["L"]]}],
        "stitches": [[["a", 1], ["a", 0], 1]],
    }
    view = s.layout(g)
    g["panels"][0].update(verts=[2, 7], edges=[["L"], ["Q"]])
    assert s.layout(g) == view
    with pytest.raises(ValueError, match="Unexpected"):
        s.layout({**g, "relations": [0]})
    key, _, rev = s.placements(view)[0]
    assert rev == 1 and key == ("a", "a", 1, 1)


def test_link_order_unknown_and_reversed():
    view = {
        "sizes": {"a": 3, "b": 3},
        "links": [[["a", 2], ["b", 0], 1], [["b", 1], ["a", 0], 0]],
    }
    key = ("a", "b", 1, 0)
    bank = {key: (3, {3: 1.5})}
    fit = {key: s.src.Conditional([(0, (), 3)], None)}
    pred = s.predict(view, 1, bank, fit)
    assert pred["missing"] == [0]
    for codes in pred["ops"].values():
        assert codes == [0, ["gather", 1, 1.5]]
