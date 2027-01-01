import numpy as np
import torch

from experiments.structure import incident_reader as m
from experiments.structure.fit_incident_reader import verify


def test_relabel_rotate_and_reverse_operands():
    sizes = {"a": 3, "b": 4, "c": 5}
    seams = [(("a", 0), ("b", 1), 0), (("c", 2), ("a", 1), 1), (("b", 2), ("b", 3), 0)]
    names = {"a": "z", "b": "u", "c": "q"}

    def move(e):
        return names[e[0]], (e[1] + 2) % sizes[e[0]]

    u = {names[k]: n for k, n in sizes.items()}
    t = [(move(b), move(a), f) for a, b, f in seams[::-1]]
    assert m.signature(sizes, seams) == m.signature(u, t)
    x = m.features(sizes, seams)
    assert np.array_equal(x, m.features(u, t)[::-1, ::-1])
    model = m.Reader()
    a = torch.from_numpy(x)
    l, _ = model(a)
    r, _ = model(a.flip(1))
    assert torch.allclose(l, r[:, [0, 2, 1, 4, 3]])
    assert (
        m.normalize(a, torch.zeros(50), torch.ones(50), "pair")[
            :, :, 23:
        ].count_nonzero()
        == 0
    )


def test_wrong_donor_and_receiver_tolerance():
    pred = torch.tensor(
        [[1.0, 0.05], [3.0, 1.5], [4.0, 1.4], [0.0, 0.0]], dtype=torch.float64
    )
    truth = torch.tensor(
        [[1.0, 0.06, 150.0], [4.0, 1.5, 80.0], [4.0, 1.5, 100.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    assert verify(pred, truth) == [0, 0, 1, 3, 2, 1, 4]
