import numpy as np
import pytest

from experiments.structure import port_panels as m


def sample():
    return {
        "panels": [{"name": p, "edges": [["line"]] * 4} for p in ("a", "b")],
        "stitches": [
            [["b", 0], ["a", 2], 0],
            [["a", 0], ["b", 2], 1],
            [["a", 3], ["a", 1], 0],
        ],
        "relations": [["gather", 0, 1.3], 0, ["ease", 1, 0.15]],
    }


def test_attachment_and_self_pair():
    panels, labels = m.extract(sample())
    bank = {k: (c, {c: t}) for k, c, t in labels}
    out = m.assemble(panels.items(), bank, True)
    assert out["stitches"] == [
        [["a", 1], ["a", 3], 0],
        [["a", 0], ["b", 2], 1],
        [["a", 2], ["b", 0], 0],
    ]
    assert out["operations"] == [["ease", 0, 0.15], 0, ["gather", 1, 1.3]]
    with pytest.raises(ValueError):
        m.assemble([("a", panels["a"])], bank, True)


def test_plain_blind_to_labels():
    a = sample()
    b = {**a, "relations": [0, 0, 0]}
    v, k = m.extract(a)
    u, _ = m.extract(b)
    bank = {key: (0, {0: 0, c: t}) for key, c, t in k}

    def fit(x):
        return m.prepare({p: [0] for p in x.items()}, np.ones((1, 1)), False)

    assert m.solve(fit(v), 0, bank, False) == m.solve(fit(u), 0, bank, False)
    assert v != u
    assert (
        m.solve(
            m.prepare({p: [0] for p in v.items()}, np.ones((1, 1)), True), 0, bank, True
        )["operations"][0][0]
        == "ease"
    )


def test_remote_edge_index_can_change():
    p, r = m.extract(sample())
    other = sample()
    other["stitches"][1][1][1] = 3
    q, _ = m.extract(other)
    assert p["a"] == q["a"] and p["b"] != q["b"]
    combo = m.assemble(
        [("a", p["a"]), ("b", q["b"])], {k: (c, {c: t}) for k, c, t in r}, True
    )
    assert combo["stitches"][1][1] == ["b", 3]
