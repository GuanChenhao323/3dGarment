import torch

from experiments.structure import chord_influence as c


def test_huber_limits_a_single_large_error():
    x = torch.ones((10, 1), dtype=torch.double)
    y = torch.zeros((10, 2), dtype=x.dtype)
    y[-1] = torch.tensor([300.0, 400.0])
    w = c.trainer.solve(x, y)
    v = c.robust(x, y, w)
    assert c.objective(x, y, v) < c.objective(x, y, w)
    assert torch.allclose(v, torch.tensor([[6.0, 8.0]], dtype=x.dtype) / 19)
    bands = list(c.breakdown("test", x, y, w))
    assert sum(r["ports"] for r in bands) == 20
    assert bands[0]["losses"] == bands[3]["losses"] == 9
    assert bands[2]["wins"] == bands[5]["wins"] == 1
    assert bands[5]["delta_um"] == -10000


def test_group_exclusion_and_cap():
    x = torch.ones((10, 1), dtype=torch.double)
    y = torch.zeros((10, 2), dtype=x.dtype)
    y[:2, 0] = 1000
    data = {k: (x, y) for k in c.trainer.ARMS}
    err = c.predict(data, torch.arange(5).repeat_interleave(2))
    for e in err.values():
        assert torch.equal(e[:2], y[:2, 0])
    assert torch.equal(err["ridge_exposed"][2:], torch.full_like(y[2:, 0], 10))
    assert c.summarize(err, [2] * 5)[1][0]["advance"] == 0
