import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from given_incidence import strip


def test_graph_unchanged_by_contours_and_rules():
    g = {
        "meta": {},
        "panels": [
            {"name": "a", "verts": [[0, 0], [10, 0], [0, 10]], "edges": [["line"]] * 3}
        ],
        "stitches": [[["a", 1], ["a", 0], 1]],
    }
    other = deepcopy(g)
    other["panels"][0].update(
        verts=[[9, 99], [100, 25], [100, 6]],
        edges=[["arc", 10], ["line"], ["quad", [10, 9]]],
        place=[20] * 6,
    )
    other["relations"] = [["gather", 1, 1.25]]
    assert (
        strip(g)
        == strip(other)
        == {"sizes": {"a": 3}, "stitches": g["stitches"], "status": "ok"}
    )
