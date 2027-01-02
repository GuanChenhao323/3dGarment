from experiments.structure.packed_flip_control import flags


def test_placement_distinguishes_paired_edge_direction():
    def panel(i, verts):
        return {
            "name": f"p00{i}",
            "verts": verts,
            "place": [0, 0, 0, 0, 0, 0],
            "edges": [["line"]] * 3,
        }

    drawing = {
        "meta": {"units": "mm", "n_panels": 2, "n_stitches": 1, "compact_mirror": 0},
        "panels": [
            panel(0, [[0, 0], [12, 0], [0, 10]]),
            panel(1, [[12, 0], [0, 0], [0, -10]]),
        ],
        "stitches": [[["p000", 0], ["p001", 0], 0]],
    }
    assert flags(drawing) == [1]
    assert drawing["stitches"][0][2] == 0
    drawing["panels"][1]["verts"] = [[0, 0], [12, 0], [0, 10]]
    drawing["stitches"][0][2] = 1
    assert flags(drawing) == [0]
    assert drawing["stitches"][0][2] == 1
