import numpy as np
from condition_image_pairs import Conditional, active_masks, predict
from decode_image_incidence import Decoder
from diagnose_image_inventory import assess, force
from score_image_incidence import structure_of


def fixture():
    vocab = [
        ["name", "a"],
        ["name", "b"],
        ["mask", "a", 1, 0, 0],
        ["mask", "b", 1, 0, 0],
        ["seam", "a", 0, "b", 0, 0],
        ["seam", "a", 0, "b", 0, 1],
        ["mask", "b", 1, 0, 0, 0],
    ]
    d = Decoder(vocab)
    x = np.array([[1, 1, 1, 1, 1, 0, 0]] * 10 + [[1, 1, 1, 0, 0, 1, 1]] * 30)
    p = np.array([0.9, 0.9, 0.9, 0.9, 0.3, 0.7, 0.1])
    graph = d.graph([0, 1, 2, 3, 5], "joint")
    return d, x, p, graph


def test_mask_frequency_ignores_different_boundaries():
    d, x, p, graph = fixture()
    model = Conditional(d, x)
    updated = model.update(active_masks(graph), p)
    assert updated[4] == (8 * 0.3 + 10) / 18 and updated[5] == (8 * 0.7) / 18
    assert p[4] == 0.3 and p[5] == 0.7
    result = predict(model, graph, p)
    assert result["sizes"] == graph["sizes"] and result["stitches"][0][2] == 0
    assert assess(result, structure_of(graph))["mask_exact"] == 1
    assert assess(result, structure_of(graph))["exact"] == 0


def test_fixed_roster_and_no_constraint_leak():
    d, x, p, g = fixture()
    eq = d.eq
    p[6] = 1
    names = active_masks(g)
    roster = d.graph(force(d, d.scores(p), names, "roster"), "joint")
    assert roster["sizes"] == g["sizes"] and d.eq is eq
    assert force(d, d.scores(p), [("name", "z")], "names") is None
    assert d.eq is eq
    assert predict(Conditional(d, x), {"status": "search_failed"}, p) == {
        "status": "search_failed"
    }


def test_unobserved_pair_uses_image():
    d, x, p, g = fixture()
    model = Conditional(d, x[10:])
    assert np.allclose(model.update(active_masks(g), p), p)
