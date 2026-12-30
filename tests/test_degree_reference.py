"""Verify the reference-only score maps the right named states to each table."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_reference_cells(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.grade_degree_forest import reference_cells

    graph = {"states": [[-1, 0, 1, 2, 4], [-1, 0, 2], [-1, 0], [-1, 0]]}
    f = SimpleNamespace(
        search=SimpleNamespace(
            keys=[("a",), ("b",), ("c",), ("d",), ("a", "a"), ("a", "b")]
        ),
        edges=[(0, 1), (1, 2), (2, 3)],
        sizes=[(5, 3), (3, 2), (2, 2)],
        starts=np.array([0, 15, 21, 25]),
    )
    panels = {"c": (), "b": (), "a": ()}
    seams = [(("a", 0), ("a", 1), 1), (("a", 2), ("b", 0), 0), (("b", 1), ("a", 3), 1)]
    # Four ports on a, two on b, c present with none, d absent.
    np.testing.assert_array_equal(
        reference_cells((panels, seams), f, graph), [14, 20, 23]
    )
    np.testing.assert_array_equal(
        reference_cells((panels, seams[:1]), f, graph), [10, 18, 23]
    )
    assert reference_cells((panels, seams[:2]), f, graph) is None
    assert reference_cells(({**panels, "e": ()}, seams), f, graph) is None
