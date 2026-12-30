import pytest


def test_partition_gap():
    pytest.importorskip("torch")
    from experiments.structure.edge_partition_gap import summarize

    f = {0: 23.0, 2: 20.0, 32: 18.0}
    for t in (15.0, 16.0, 17.0, 18.0):
        r = summarize(f, 18.0, t)
        assert r["winner"] + r["legal"] == r["total"]
        assert r["positive"] == int(t < 18)
        assert r["larger"] == r["dominant"] == int(t < 16)
    with pytest.raises(ValueError):
        summarize(f, 18.0, 19.0)
    with pytest.raises(ValueError):
        summarize({**f, 2: 24.0}, 18.0, 17.0)
