from unittest.mock import patch

import pytest

from experiments.structure import cut_cascade as c


@pytest.mark.parametrize(
    ("checks", "key", "total"),
    [([[]], "early", 1), ([[1], []], "wide", 2), ([[1], [2]], "early", 2)],
)
def test_solve_count(checks, key, total, monkeypatch):
    drawing = {"geometry": {"stitches": []}}
    calls = []

    def project(d, ops, radius):
        calls.append(radius)
        return {k: {"status": "ok", "step": {}} for k in ops}

    monkeypatch.setattr(c.src, "project", project)
    monkeypatch.setattr(c.src, "geometry", lambda x: x)
    monkeypatch.setattr(c.src.solver, "restore", lambda x: x)
    monkeypatch.setattr(c.src.motion, "peak", lambda a, b: 0.0)
    with patch.object(c, "failures", side_effect=checks):
        k, _, issues, sol = c.execute(drawing, drawing, [])
    assert k == key and len(sol) == total == len(calls)
    assert issues == checks[0 if k == "early" else 1]


def test_no_silent_solver_rejection(monkeypatch):
    drawing = {"geometry": {"stitches": []}}
    monkeypatch.setattr(c.src, "geometry", lambda x: x)
    monkeypatch.setattr(c.src.motion, "peak", lambda a, b: 0.0)
    monkeypatch.setattr(c.src, "project", lambda *a: {"early": {"status": "failed"}})
    with pytest.raises(ValueError, match="projection failed"):
        c.execute(drawing, drawing, [])
