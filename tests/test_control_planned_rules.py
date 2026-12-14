"""Ablations must preserve the donor and avoid duplicate optimization."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")

import control_planned_rules as c


def test_modal():
    seq = [0, ["ease", 1, 0.2], ["gather", 0, 1.5], ["gather", 1, 1.1]]
    prev = copy.deepcopy(seq)
    out = c.modal(seq)
    assert seq == prev and out == [
        0,
        ["ease", 1, 0.2],
        ["gather", 0, 1.1],
        ["gather", 1, 1.1],
    ]
    assert c.modal(out) == out


def test_reuse(monkeypatch):
    links = [[["A", 1], ["B", 2], 0]]
    d = {"status": "ok", "geometry": {"stitches": links}}
    e = {"drawing": d, "codes": {"predicted": [["gather", 1, 1.4]], "equal": [0]}}
    lookup = [0]

    def guess(t, table):
        return None, links, {"backoff": lookup}, 0, 1

    monkeypatch.setattr(c, "predict", guess)
    monkeypatch.setattr(c, "solve", lambda d, new: new)
    z = c.controls([], e, None)
    assert z["owners"] == {"lookup": "equal", "modal": "modal"}
    assert z["solutions"] == {"modal": [["gather", 1, 1.1]]}
    lookup[:] = [["gather", 1, 1.1]]
    z = c.controls([], e, None)
    assert z["owners"] == {"lookup": "lookup", "modal": "lookup"}
    assert list(z["solutions"]) == ["lookup"]
    assert c.controls([], {"drawing": {"status": "limit"}}, None) == {"status": "limit"}
