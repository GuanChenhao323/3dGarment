from experiments.structure.reference_cross import crossed, summarize


def test_separate_geometry_and_amount():
    x = crossed("gather", [120.0, 100.0], [125.0, 100.0], 1.2, 1.25)
    assert x == {"native": 0, "amount": 1, "geometry": 1, "encoded": 0}
    y = crossed("seam_equal", [103.0, 100.0], [104.0, 100.0], None, None)
    assert y == {"native": 0, "amount": 0, "geometry": 1, "encoded": 1}
    z = summarize([{"kind": "seam_equal", **y}], [{"spike": 1}, {}])
    assert z["native"]["cut"] and not z["native"]["over"]
    assert not z["encoded"]["cut"] and z["encoded"]["lost_seams"] == 1


def test_ease_direction():
    x = crossed("ease", [105.0, 100.0], [100.0, 105.0], 0.1, 0.1)
    assert not x["native"] and x["encoded"]
