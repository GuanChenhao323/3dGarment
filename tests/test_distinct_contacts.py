from pathlib import Path

import pytest


def test_counts_and_permissions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.distinct_contacts import assess, constraints, pred

    p = [(), (1, 1, 0, 0)]
    e = [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 0))]
    decoder = pred.dec.Search(
        [("a",), ("b",), ("c",), ("a", "a"), ("a", "b"), ("a", "c")],
        [p, p, p, [(), ((0, 1, 0),)], e, e],
    )

    def target(other):
        return ({"a": 2, other: 2}, [(("a", j), (other, j), 0) for j in range(2)])

    def totals(arm, picks):
        rows, b = constraints(decoder, arm, target("b"))
        return rows[:, decoder.offsets[:-1] + picks].sum(1).tolist(), b.tolist()

    for arm in ("k", "tk", "tkn", "tkp"):
        a, b = totals(arm, [1, 1, 0, 0, 2, 0])
        assert a == b
    assert totals("k", [1, 0, 0, 1, 0, 0]) == ([0], [1])
    assert totals("k", [1, 0, 1, 0, 0, 1]) == ([1], [1])
    assert totals("tk", [1, 0, 1, 0, 0, 2]) == ([2, 2, 1], [2, 2, 1])
    assert totals("tkn", [1, 0, 1, 0, 0, 2]) == ([2, 2, 1, 2], [2, 2, 1, 0])
    assert totals("tkp", [1, 0, 1, 0, 0, 2]) == ([2, 2, 1, 4], [2, 2, 1, 0])
    assert assess(target("c"), target("b"), "tk") == {
        "roster": 0,
        "partners": 0,
        "k": 1,
    }
    with pytest.raises(ValueError):
        assess(target("c"), target("b"), "tkp")
