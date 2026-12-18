import anchor_instructions as model


def test_both_anchors_learn_opposite_directions(monkeypatch):
    monkeypatch.setattr(model, "measured", lambda o: [(0, 0.0, 0)])
    t = {
        "panels": [{"name": n, "edges": [0, 0]} for n in ("a", "b")],
        "stitches": [[["a", 0], ["b", 1], 0]],
        "relations": [["gather", 1, 2]],
    }
    table, n, count = model.train([t])
    assert n == 1 and count == 2
    assert table[model.compact(["a", [1, 0], 0])] == [["gather", 1, 2], 0]
    assert table[model.compact(["b", [0, 1], 1])] == [["gather", 0, 2], 0]


def test_amount_uses_modal_class_only():
    assert model.decode([(0, 0), (1, 0.01)]) == 0
    assert model.decode([(0, 0), (3, 1), (3, 1)])[0] == "gather"
