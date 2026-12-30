from pathlib import Path

import pytest


def test_orientation(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from experiments.structure.program_longer_donor import orient

    a, b, c, d, e, f = [[i, 0] for i in range(6)]
    ops = [["seam_equal", b, a], ["ease", c, d, 0.03], ["gather", f, e, 1.3]]
    lengths = [3, 4, 1, 2, 5, 5]
    new, n = orient(ops, lambda t: lengths[t[0]])
    assert new == [ops[0], ["ease", d, c, 0.03], ["gather", e, f, 1.3]]
    assert n == {"ease": 1, "gather": 1, "ties": 1}
    assert orient(new, lambda t: lengths[t[0]]) == (
        new,
        {"ease": 0, "gather": 0, "ties": 1},
    )
    assert ops[1][1] == c and ops[2][1] == f
    with pytest.raises(ValueError):
        orient(ops, lambda t: float("nan"))
