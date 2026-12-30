"""Audit the shared group targets and the scope of the privileged correction."""

from pathlib import Path

import pytest


def test_shared_design_weight_and_grid(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from experiments.structure import train_shared_intervals as train

    groups = {
        "a": {"ids": [0, 2], "intervals": [[1.1, 1.12], [2.999, 3.0]]},
        "b": {"ids": [0, 1], "intervals": [[1.201, 1.209], [1.5, 1.5]]},
    }
    ids, j, y, w = train.targets(groups, 3)
    assert ids.tolist() == [0, 0, 1, 2] and j.tolist() == [0, 1, 1, 0]
    assert y.sum(1).tolist() == [3, 0, 1, 1]
    assert y[0, 0] == y[-1, -1] == 1
    assert w.tolist() == [0.5, 0.5, 1.0, 1.0]
    net = train.model(2).eval()
    x = torch.randn(3, 1440)
    a = net(x, ids, j)
    x[0].zero_()
    b = net(x, ids, j)
    assert not torch.equal(a[:2], b[:2])
    assert torch.equal(a[2:], b[2:])


def test_oracle_replaces_only_incorrect_amounts(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from experiments.structure.amount_timing_oracle import repair

    a, b, c, d, e, f = [(k, 0) for k in "abcdef"]
    truth = {
        (a, b): ("gather", b, 1.25, 180.0),
        (c, d): ("ease", c, 0.05, 150.0),
        (e, f): ("seam_equal", e, None, 170.0),
    }
    trace = [{"source": "gt_match", "gt": list(k)} for k in truth]
    codes = [["gather", 1, 1.4], ["ease", 0, 0.051], 0]
    adjusted, kind = repair(codes, trace, truth)
    assert kind == "gather"
    assert adjusted == [["gather", 1, 1.25], ["ease", 0, 0.051], 0]
    assert codes[0][-1] == 1.4
    with pytest.raises(ValueError, match="donor"):
        repair([["gather", 0, 1.4], *codes[1:]], trace, truth)
    with pytest.raises(ValueError, match="Incomplete"):
        repair(codes, [{"source": "unmatched"}, *trace[1:]], truth)
    z, k = repair([adjusted[0], ["ease", 0, 0.15], 0], trace, truth)
    assert k == "ease" and z[1] == ["ease", 0, 0.05]
