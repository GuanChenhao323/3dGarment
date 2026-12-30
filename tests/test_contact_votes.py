from pathlib import Path

import numpy as np
import pytest


def test_contact_vote(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    torch = pytest.importorskip("torch")
    from experiments.structure.predict_contact_votes import (
        choose,
        dec,
        matrix,
        nearest,
        vote,
    )

    x = torch.tensor([[1, 0], [2, 0], [1, 1], [0, 1]])
    assert nearest(x, x[:1], 3).tolist() == [[0, 1, 2]]
    a = np.array([[3, 4, 3], [4, 6, 4], [4, 6, 2], [3, 4, 3], [4, 6, 4]])
    assert vote(a, [4, 6, 4], 3) == ([3, 4, 3], 2, 2)
    assert vote(a, [3, 4, 3], 2) == ([4, 6], 3, 2)
    assert choose(3, 2, 0.1) and not choose(3, 2, 0.5)
    assert not choose(3, 2, np.log(3.5 / 2.5))
    s = dec.Search(
        [("a",), ("b",), ("a", "a"), ("a", "b")],
        [
            [(), (1, 1, 1, 1)],
            [(), (1, 1, 0, 0)],
            [(), ((0, 1, 0),)],
            [(), ((2, 0, 0), (3, 1, 0))],
        ],
    )
    assert matrix(s)[:, [1, 3, 5, 7]].sum(1).tolist() == [2, 3, 1]
