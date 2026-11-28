from scripts.native_stitch_indices import load_indexed_native


def test_marked_native_seam_does_not_shift_later_material_labels():
    def panel(vertices):
        return {
            "vertices": vertices,
            "edges": [{"endpoints": [i, (i + 1) % 4]} for i in range(4)],
        }

    def pair(index):
        return [{"panel": side, "edge": index} for side in ("A", "B")]

    data = {
        "properties": {"units_in_meter": 100},
        "pattern": {
            "panels": {
                "A": panel([[0, 0], [8, 0], [8, 10], [0, 10]]),
                "B": panel([[0, 0], [0, 10], [8, 10], [8, 0]]),
            },
            "stitches": [pair(0), [*pair(1), "right_wrong"], pair(2)],
        },
    }
    pattern, indexed = load_indexed_native(data)
    assert [*indexed] == [0, 2]
    assert indexed[2] is pattern.stitches[1]
    assert (indexed[2].a, indexed[2].b) == (("A", 2), ("B", 1))
