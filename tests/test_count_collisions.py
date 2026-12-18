from audit_count_collisions import Inventory, encoded


def shape_of(rings, prefix):
    panels = []
    pairs = []
    for group in rings:
        for k, j in zip(group, group[1:] + group[:1], strict=True):
            panels.append(
                {"name": f"{prefix}{k}", "edges": [0, 0, 0], "verts": [0, 0, 0]}
            )
            pairs.append([[f"{prefix}{k}", 1], [f"{prefix}{j}", 0], 0])
    return encoded(
        {
            "meta": {},
            "panels": sorted(panels, key=lambda p: p["name"]),
            "stitches": pairs,
        }
    )


def test_degree_preserving_collision_and_renaming():
    a = Inventory()
    a.add(1, *shape_of(["012345"], "skirt_panel_"))
    a.add(2, *shape_of(["012", "345"], "skirt_panel_"))
    a.add(3, *shape_of(["012345"], "skirt_front_"))
    results, examples = a.results()
    assert [v["classes"] for v in results] == [1, 2, 2]
    assert [v["errors"] for v in results] == [1, 1, 1]
    assert examples["degrees"] == [[1, 2]]
    assert results[0]["affected"] == 3
