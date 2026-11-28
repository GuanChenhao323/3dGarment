import numpy as np
import pytest

from scripts.native_stitch_indices import load_indexed_native, material_registrations
from sewable.core.constraints import Constraint, ConstraintGraph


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
    graph = ConstraintGraph()
    a, b = indexed[2].a, indexed[2].b
    graph.add(Constraint("notch_pair", {"a": b, "s": 0.3, "b": a, "t": 0.2}, "harvested"))
    graph.add(Constraint("notch_pair", {"a": a, "s": 0.75, "b": b, "t": 0.85}, "harvested"))
    marks = material_registrations(data, graph)
    assert list(marks) == [2]
    np.testing.assert_allclose(marks[2], [[0.25,0.15],[0.8,0.7]])
    graph.add(Constraint("notch_pair", {"a": a, "s": 0.5, "b": b, "t": 0.9}, "harvested"))
    with pytest.raises(ValueError,match="conflicting"):
        material_registrations(data, graph)
