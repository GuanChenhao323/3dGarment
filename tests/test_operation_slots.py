"""Integration checks with the same anonymous drawing format as the planner."""

from pathlib import Path

import numpy as np
import pytest


def test_slot_retrieval_and_address_guard(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from anonymous_pattern import CLOSE, END, FREE, OPEN, plan
    from edge_program import meta

    from experiments.structure import draw_operation_contours as p

    actions = [OPEN, FREE, CLOSE, FREE, END]
    names, stitches, _ = plan(actions)
    base = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 40.0], [0.0, 40.0]])
    obj = {
        "meta": meta(names, stitches),
        "panels": [
            {
                "name": names[0],
                "verts": base.tolist(),
                "place": [0.0] * 6,
                "edges": [["line"] for _ in range(4)],
            }
        ],
        "stitches": stitches,
    }
    aligned = [["gather", 0, 1.3]]
    current = {
        "drawing": {"status": "ok", "geometry": obj},
        "rules": {"aligned": aligned, "mode": [0]},
    }
    orders = np.tile(np.arange(2), (500, 1))
    centered = p.shape.centered(base)
    lookup = {
        ("cuff", (True, False, True, False)): (
            np.arange(2),
            np.array([[3, -1, 4, -1], [0, -1, 0, -1]]),
            np.stack([centered * 2, centered]),
        )
    }
    proposal = {"actions": actions, "slots": ["cuff"]}
    out = p.draw(current, proposal, lookup, orders, 0)
    (panel,) = out["panels"]
    assert panel["near"] == [0, 1]
    assert panel["image"] == panel["mode"] == panel["different"] == 1
    assert panel["peak_um"]["operation"] > panel["peak_um"]["image"] > 0
    for branch in out["outputs"].values():
        assert branch["status"] == "ok"
        assert branch["geometry"]["stitches"] == stitches
        assert branch["geometry"]["panels"][0]["name"] == "p000"
    # Anonymous names have no corresponding key in the training bank.
    with pytest.raises(ValueError, match="interpolation drift"):
        p.draw(current, dict(proposal, slots=names), lookup, orders, 0)
    # Changing stitch orientation without updating the drawing is an error.
    with pytest.raises(ValueError, match="interpolation drift"):
        p.draw(
            current, dict(proposal, actions=[OPEN + 1, *actions[1:]]), lookup, orders, 0
        )
