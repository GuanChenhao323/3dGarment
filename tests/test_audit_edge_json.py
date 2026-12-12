import audit_edge_json as a


def test_partial_list():
    row = a.locate(
        ' {"names": ["one","two"], "links": [[-1],[-1],[2', "links_first", "geometry"
    )
    assert row["names"] and not row["links"] and not row["valid_json"]
    assert row["items"] == 2 and row["unique"] == 1
    row = a.locate('{"names":["a","b","clipped', "shapes_first", "program")
    assert row["items"] == 2 and not row["names"]
    row = a.locate('{"names":[],"links":[],"shapes":[]}', "links_first", "geometry")
    assert row["valid_json"] and not row["compiled"] and row["shapes"]
