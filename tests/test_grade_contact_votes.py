from pathlib import Path

import pytest


def test_repeated_stitches_and_loops(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.grade_contact_votes import totals

    assert totals(
        (
            {"a": 4, "b": 2, "c": 1},
            [(("a", 1), ("b", 1), 0), (("b", 0), ("a", 0), 1), (("a", 2), ("a", 3), 0)],
        )
    ) == [3, 3, 1]
