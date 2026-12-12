import json
import math

import numpy as np
import pytest
from audit_boundary_objective import classify, objective
from audit_stitch_counts import prefix, recount
from decode_image_incidence import Decoder
from joint_boundary_partners import History

A = ["a", 0]
B = ["b", 0]
VOCAB = [
    ("name", "a"),
    ("name", "b"),
    ("mask", "a", 1, 0),
    ("mask", "a", 1, 0, 0),
    ("mask", "b", 1, 0),
    ("seam", "a", 0, "b", 0, 0),
]


def test_redundant_counts_never_complete_or_delete():
    g = {
        "meta": {"n_panels": 4, "n_stitches": 2},
        "panels": [{}, {}],
        "stitches": [[A, B, 0]],
        "relations": [],
    }
    text = json.dumps(g)
    new, changed = recount(text)
    assert changed
    g["meta"] = {"n_panels": 2, "n_stitches": 1}
    assert json.loads(new) == g
    for bad in [text[:-1], '{"meta":{},"meta":{}}', new]:
        assert recount(bad) == (bad, 0)
    assert prefix('{"verts":[[0,0],[0,0], [1,2], [5') == (3, 2, 1)
    assert prefix('{"verts":[[0,0]],"verts":[[') == (1, 1, 0)


def test_recoverability_bound():
    losing = classify(np.array([0.0, -1.0, -0.5]), False, False)
    assert losing["dominated"] and losing["lower"]
    assert classify(np.array([0.0, 1.0, -0.5]), False, False)["higher"]
    with pytest.raises(ValueError):
        classify(np.ones(3), True, False)
    with pytest.raises(ValueError):
        classify(np.array([1.0, -1.0, 0.0]), True, True)


def test_checked_assignment():
    d = Decoder(VOCAB)
    freq = History(np.array([[1, 1, 1, 0, 1, 1]], dtype=int))
    lut = {k: j for j, k in enumerate(VOCAB)}

    def evaluate(ids):
        return objective([VOCAB[j] for j in ids], lut, d, freq, np.ones(6) * 0.5)

    np.testing.assert_allclose(evaluate([0, 1, 2, 4, 5]), [-0.5, 0.5, 5 / 9])
    with pytest.raises(ValueError):
        evaluate([0, 1, 2, 4])


def test_directed_codes_follow_generated_order():
    pytest.importorskip("torch")
    from fit_joint_intent import labels
    from infer_joint_intent import code

    for first, second in ((A, B), (B, A)):
        for side in (0, 1):
            for name, value in (("ease", 0.08), ("gather", 1.25)):
                g = {
                    "meta": {"n_panels": 2, "n_stitches": 1},
                    "panels": [{"name": "a"}, {"name": "b"}],
                    "stitches": [[first, second, 0]],
                    "relations": [[name, side, value]],
                }
                _, cls, amount = next(labels(g, "program", {VOCAB[-1]: 5}, {}))
                logits = np.zeros(10)
                logits[cls] = 10
                logits[5 + cls] = amount
                kind, got, ratio = code(first, second, logits)
                assert (kind, got) == (name, side)
                assert math.isclose(value, ratio)
                with pytest.raises(ValueError):
                    list(labels(g, "geometry", {VOCAB[-1]: 5}, {}))


def test_conditional_mass_and_shared_gradient():
    torch = pytest.importorskip("torch")
    from fit_joint_intent import Joint

    net = Joint(3, Decoder(VOCAB))
    x = torch.tensor([[1.0, 0.0, 2.0]])
    p = net.probability(net.trunk(x))
    torch.testing.assert_close(p[:, 0], p[:, 2] + p[:, 3])
    torch.testing.assert_close(p[:, 1], p[:, 4])
    net.loss(
        x,
        torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0, 1.0]]),
        torch.tensor([0]),
        torch.tensor([[5.0, 3.0, 0.2]]),
    ).backward()
    for layer in (net.trunk[0], net.incidence, net.head[-1]):
        assert (
            torch.isfinite(layer.weight.grad).all()
            and layer.weight.grad.abs().sum() > 0
        )
