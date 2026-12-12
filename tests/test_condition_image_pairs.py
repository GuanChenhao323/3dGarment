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


def test_joint_score_and_mask_conditioned_consistency():
    from joint_boundary_partners import History, solve_case

    d, x, p, g = fixture()
    base = d.graph(d.joint(d.scores(p)), "joint")
    r = solve_case(d, History(x), p, {"joint": base, "retrieve": g, "rank": 1})
    assert r["image"] == base
    assert r["conditional"]["stitches"][0][-1] == 0
    assert r["centered"]["stitches"][0][-1] == 0


def test_joint_self_pair_uses_one_mask():
    from joint_boundary_partners import History, solve_case

    vocab = [
        ["name", "a"],
        ["mask", "a", 1, 1, 0],
        ["mask", "a", 1, 1, 0, 0],
        ["seam", "a", 0, "a", 1, 0],
    ]
    d = Decoder(vocab)
    x = np.array([[1, 1, 0, 1], [1, 0, 1, 1]])
    p = np.array([1.0, 0.9, 0.1, 1.0])
    g = d.graph([0, 1, 3], "joint")
    r = solve_case(d, History(x), p, {"joint": g, "retrieve": g, "rank": 1})
    assert r["variables"] == 4 and r["image"] == r["conditional"] == g
