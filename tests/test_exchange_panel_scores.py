import pytest
from exchange_panel_scores import crossed, verify
from propose_bundle_graphs import Search


def test_all_values_including_absences_move_together():
    d = Search([("a",), ("a", "a")], [[(), (1, 1, 0)], [(), ((0, 1, 0),)]])
    z = {"flat": [0, 1, 2, 3], "degree": [4, 5, 6, 7]}
    x = crossed(d, z, "degree_panels")
    assert x.tolist() == [4, 5, 2, 3]
    assert crossed(d, z, "degree_links").tolist() == [0, 1, 6, 7]
    p = d.decode(x)["joint"]
    verify(d, x, p)
    with pytest.raises(ValueError):
        verify(d, x, {**p, "actions": []})
    with pytest.raises(ValueError):
        crossed(d, dict(z, flat=[1, 2]), "degree_panels")


@pytest.mark.parametrize("change", ["gain", "loss"])
@pytest.mark.parametrize(
    "left,right,key",
    [(0, 0, "neither"), (1, 0, "panels"), (0, 1, "links"), (1, 1, "both")],
)
def test_partition_keeps_loss_direction(change, left, right, key):
    from grade_panel_exchange import attribute

    base = int(change == "loss")
    result = {
        "flat": base,
        "degree": 1 - base,
        "degree_panels": base ^ left,
        "degree_links": base ^ right,
    }
    assert attribute({k: {"incidence": v} for k, v in result.items()}) == (change, key)
