import numpy as np
import torch
from predict_given_cycles import classify
from train_cycle_messages import pack
from train_cycle_shape import channels, network, view


def drawing(size=1):
    def panel(k, s):
        return {
            "name": k,
            "verts": [[2, 1], [2 + 2 * s, 1], [2, 1 + 4 * s]],
            "edges": [["line"], ["quad"], ["line"]],
        }

    return {
        "meta": {},
        "panels": [panel("a", size), panel("b", 1)],
        "stitches": [[["a", 0], ["b", 1], 0]],
    }


def test_features_ignore_labels_and_panel_scale_until_metric():
    a = drawing()
    b = drawing(3)
    b["relations"] = [["ease", 1, 0.1]]
    b["panels"][0]["place"] = [2, 3]
    r = channels(a)
    s = channels(b)
    np.testing.assert_allclose(view(r, "shape")[0], view(s, "shape")[0])
    assert r[0].shape == (2, 24)
    assert not np.allclose(s[0][:, 23], r[0][:, 23])
    assert s[0][0, 23] == -s[0][1, 23]


def test_equal_initial_functions():
    r = channels(drawing())
    x = torch.randn(1, 1440) / 38
    for a in ("graph", "shape", "metric"):
        torch.manual_seed(1212)
        v, z = network(a)(x, pack([view(r, a)]), "graph")
        if a == "graph":
            v0, z0 = v, z
        torch.testing.assert_close(v, v0)
        torch.testing.assert_close(z, z0)


def test_keep_ties_in_diagnostic():
    r = classify(torch.tensor([[2.0, 1.0, 1.0, 0.0, 0.0]]), torch.zeros(1, 4))
    assert r["shortlist"] == [[1, 1, 1, 0, 0]] and r["commands"] == [0]
