from pathlib import Path

import numpy as np
import pytest


def test_signed_rotation_not_reflection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from propose_bundle_graphs import Search

    from experiments.structure import source_cover as cover

    # A cycle of four parallel links. The two boundaries must agree on a single
    # rotation for all links, even though each seam could match in isolation.
    s = Search(
        [("a",), ("b",), ("a", "b")],
        [
            [(), (1, 1, 1, 1)],
            [(), (1, 1, 1, 1)],
            [(), tuple((j, j, 0) for j in range(4))],
        ],
    )
    host = s.offsets[:-1] + 1
    for direction in (1, -1):
        t = (
            {"x": 4, "y": 4},
            [(("x", j), ("y", (direction * j + 1) % 4), 0) for j in range(4)],
        )
        for stage in cover.STAGES:
            v = cover.solve(s, host, host[None, :], t, stage)
            assert (v["status"] == "found") == (
                direction == 1 or stage in ("triple", "incidence")
            )


def test_omission_consumes_a_source(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from propose_bundle_graphs import Search

    from experiments.structure import source_cover as cover

    s = Search(
        [("a",), ("b",), ("a", "a")],
        [[(), (1, 1, 0)], [(), (0, 0, 0)], [(), ((0, 1, 0),)]],
    )
    host = s.offsets[:-1] + 1
    absent = s.offsets[:-1] + np.array([1, 0, 1])
    t = ({"x": 3}, [(("x", 0), ("x", 1), 0)])
    for stage in cover.STAGES:
        assert cover.solve(s, host, host[None, :], t, stage)["status"] == "infeasible"
        assert cover.solve(s, host, absent[None, :], t, stage)["sources"] == [0]
