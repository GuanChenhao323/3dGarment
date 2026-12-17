import copy
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from sewable.core.native_seams import load_native_seams
from sewable.core.pattern import FormatError, load_garmentcode
from sewable.pipeline.mesh import mesh_pattern


def fixture(cw_a, cw_b):
    def panel(cw):
        v = [[0, 0], [20, 0], [20, 25], [0, 25]]
        return {
            "vertices": v[::-1] if cw else v,
            "edges": [{"endpoints": [i, (i + 1) % 4]} for i in range(4)],
            "translation": [0, 0, 0],
            "rotation": [0, 0, 0],
        }

    def pair(i):
        return [{"panel": name, "edge": i} for name in ("A", "B")]

    return {
        "pattern": {
            "panels": {"A": panel(cw_a), "B": panel(cw_b)},
            "stitches": [pair(0), [*pair(1), "right_wrong"], pair(2)],
        }
    }


@pytest.mark.parametrize(("a", "b"), list(product((False, True), repeat=2)))
def test_loader_keeps_order_and_source(a, b):
    obj = fixture(a, b)
    saved = copy.deepcopy(obj)
    p = load_native_seams(obj)
    assert obj == saved and len(p.stitches) == 3
    assert [s.meta["native_index"] for s in p.stitches] == [0, 1, 2]
    assert [s.flip for s in p.stitches] == [a == b, a != b, a == b]
    assert all(s.flip_source == "declared" for s in p.stitches)
    assert len(load_garmentcode(obj).stitches) == 2


@pytest.mark.parametrize(("a", "b"), list(product((False, True), repeat=2)))
def test_rest_pairs_against_boxmesh(a, b):
    # Use the upstream parser and range swap on three six-node edge ranges.
    BoxMesh = pytest.importorskip("pygarment.meshgen.boxmeshgen").BoxMesh
    obj = fixture(a, b)
    native = BoxMesh.__new__(BoxMesh)
    native.pattern = obj["pattern"]
    native.stitches = []
    native.panels = {
        name: SimpleNamespace(
            edges=[
                SimpleNamespace(
                    label=None,
                    n_edge_verts=6,
                    curve=SimpleNamespace(length=lambda: 20),
                    vertex_range=list(range(6)),
                )
                for _ in range(4)
            ]
        )
        for name in ("A", "B")
    }
    native.read_stitches()
    p = load_native_seams(obj)
    mesh = mesh_pattern(p, 25, use_triangle=True)
    for i, (s, t, ids) in enumerate(
        zip(native.stitches, p.stitches, mesh.seam_pairs, strict=True)
    ):
        u, v = native._swap_stitch_ranges(s)
        assert s.edge_1 == s.edge_2 == i
        # Recover raw direction from identifiers of the original end vertices.
        orient = []
        for side, (key, j) in enumerate((t.a, t.b)):
            pan = p.panels[key]
            start, end = obj["pattern"]["panels"][key]["edges"][i]["endpoints"]
            xy = mesh.rest_2d[ids[[0, -1], side]]
            orient.append(
                [
                    int(
                        np.argmin(
                            np.linalg.norm(pan.vertices[[start, end]] - point, axis=1)
                        )
                    )
                    for point in xy
                ]
            )
            np.testing.assert_allclose(
                xy, pan.vertices[[start, end]][orient[-1]], atol=1e-7
            )
        assert sorted(zip(*orient, strict=True)) == sorted(
            [(u[0] // 5, v[0] // 5), (u[-1] // 5, v[-1] // 5)]
        )


@pytest.mark.parametrize("bad", ["unknown", "repeat", "negative", "bool"])
def test_malformed_records_are_rejected(bad):
    obj = fixture(False, False)
    rows = obj["pattern"]["stitches"]
    if bad == "unknown":
        rows[1][-1] = "unknown"
    elif bad == "repeat":
        rows.append(rows[0])
    else:
        rows[0][0]["edge"] = -1 if bad == "negative" else True
    with pytest.raises(FormatError):
        load_native_seams(obj)
