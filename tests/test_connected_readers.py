import pytest
from generate_connected_donors import make_reader
from predict_connected_readers import catalog, materialize
from stitch_topology import structure


def source(n):
    return (
        {"a": n, "b": 4, "c": 4, "d": n},
        [(("a", 0), ("b", 1), 1), (("c", 0), ("b", 2), 0), (("c", 2), ("d", 0), 1)],
        [0, ["gather", 0, 1.1], 0],
    )


def test_reconstruct():
    bank = [source(i + 3) for i in range(64)]
    raw = [
        {
            p: {"name": p, "verts": [[i, i]] * n, "edges": [["line"]] * n}
            for p, n in g[0].items()
        }
        for i, g in enumerate(bank)
    ]
    item = {
        "neighbors": list(range(64)),
        "distance": [[0, 0, 1, 1, 0]],
        "compatible": [[0, 0, 1, 1, 0]],
    }
    rows, lists = catalog(item, bank, make_reader(bank))
    assert len(rows) == 65 and lists["distance"] == lists["compatible"] == [
        *range(63),
        64,
    ]
    g = materialize(rows[-1], raw)
    assert [p["verts"][0][0] for p in g["panels"]] == [0, 0, 1, 1]
    assert rows[-1][1] == 1 and structure(g) == rows[-1][0][:2] and "relations" not in g
    item["distance"][0][-1] = 1
    with pytest.raises(ValueError):
        catalog(item, bank, make_reader(bank))


def test_slot_drift():
    with pytest.raises(ValueError):
        materialize(
            (source(3), 0, ((0, ("a",)),)),
            [{"a": {"name": "a", "verts": [[1, 1]], "edges": [["line"]]}}],
        )
