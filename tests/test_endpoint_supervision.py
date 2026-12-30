from itertools import product

import pytest


def test_operand_order():
    pytest.importorskip("torch")
    from experiments.structure.endpoint_supervision import expand_bundle

    for flag, code in product(range(4), range(7)):
        a, b = expand_bundle(("x", "x"), [(0, 2, flag)], [code])
        assert a[:2] == ("x", 0) and b[:2] == ("x", 2)
        if code == 0:
            assert a[2] == b[2] == 0
        else:
            ordered = (a, b) if flag < 2 else (b, a)
            donor = 0 if code in (1, 3, 5) else 1
            assert ordered[donor][2] == (1 if code <= 2 else 3)
            assert ordered[1 - donor][2] == ordered[donor][2] + 1


def test_count_gradient():
    torch = pytest.importorskip("torch")
    from experiments.structure.endpoint_supervision import ARMS, Field

    obs = [
        [],
        [("a", 0, 3), ("b", 0, 4)],
        [("a", 0, 4), ("b", 0, 3)],
        [],
        [("a", 0, 3), ("c", 1, 4)],
    ]
    z = torch.tensor([0.0, 2.0, 1.0, -2.0, 1.0], dtype=torch.double, requires_grad=True)
    p = torch.cat([z[:3].softmax(0), z[3:].softmax(0)])
    field = Field(obs)
    for arm in ARMS:

        def encode(v, arm=arm):
            k, i, r = v
            return (k, i, {"occupancy": 0, "kind": (r + 1) // 2, "directed": r}[arm])

        cols = sorted({encode(t) for row in obs for t in row})
        actual = field.score(p[None, :], torch.tensor([[1, 3]]), arm)[0]
        risk = 0
        for c in cols:
            mean = 0
            for i, j in product(range(3), range(3, 5)):
                mean += p[i] * p[j] * sum(encode(t) == c for t in obs[i] + obs[j])
            risk += 0.5 * (mean - sum(encode(t) == c for t in obs[1])) ** 2
        torch.testing.assert_close(actual, risk)
        grads = [
            torch.autograd.grad(v, z, retain_graph=True)[0] for v in (actual, risk)
        ]
        torch.testing.assert_close(*grads)

    # Correct address and operation with a reversed donor.
    v = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]])
    assert [field.score(v, torch.tensor([[1, 3]]), k).item() for k in ARMS] == [
        0.0,
        0.0,
        2.0,
    ]
