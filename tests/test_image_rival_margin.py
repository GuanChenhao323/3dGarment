import pytest


def test_same_features_and_ties(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    torch = pytest.importorskip("torch")
    from experiments.structure.image_rival_margin import neighbors, summary

    assert neighbors(torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 1.0]])) == [1, 0, 0]
    with pytest.raises(ValueError):
        neighbors(torch.zeros(3, 2))
    vals = [(120, 19), (100, 0), (0, 101), (0, None)]
    rows = [
        {
            "scores": {
                "joint": {
                    "views": {
                        "self": {"margin": a},
                        "near": {"margin": b}
                        if b is not None
                        else {"failure": "node_limit"},
                    }
                }
            },
            "substitutes": {"near": 2},
            "same": {"near": 0},
        }
        for a, b in vals
    ]
    s = summary(rows, "joint", "near", "g")
    assert [
        s[k]
        for k in (
            "n",
            "failed",
            "higher",
            "tie",
            "lower",
            "actual_win",
            "sub_win",
            "distinct",
        )
    ] == [4, 1, 1, 1, 1, 1, 1, 1]
