import torch
from propose_bundle_graphs import Search
from train_graph_normalization import Catalog


def test_exact_partition_and_duplicate_invariance():
    search = Search(
        [("a",), ("a", "a")], [[(), (1, 1, 0), (1, 0, 1)], [(), ((0, 1, 0),)]]
    )
    # Two coupled binary choices. Presence pools two fine masks.
    y = torch.tensor([[0, 3], [1, 4], [2, 4]])
    c = Catalog(search, y)
    assert len(c.keys) == 2
    z = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]] * 3, requires_grad=True)
    idx = torch.arange(3)
    fine, local = c.losses(z, y, idx, "local")
    alt, cache = c.losses(z, y, idx, "cache")
    assert torch.equal(fine, alt)
    a, b, d, e, f = z[0].unbind()
    u = torch.logaddexp(b, d)
    true_graph = (a + e + 2 * (u + f)) / 3
    true_fine = (a + e + b + f + d + f) / 3
    norm = torch.logaddexp(a, u) + torch.logaddexp(e, f)
    torch.testing.assert_close(fine, norm - true_fine)
    torch.testing.assert_close(local, norm - true_graph)
    torch.testing.assert_close(cache, torch.logaddexp(a + e, u + f) - true_graph)
    assert cache < local
    (cache + fine).backward()
    assert torch.isfinite(z.grad).all()


def test_cartesian_cache_matches_local_including_gradient():
    s = Search([("a",), ("b",)], [[(), (0, 0, 0)]] * 2)
    y = torch.tensor([[0, 2], [1, 2], [0, 3], [1, 3]])
    c = Catalog(s, y)
    z = torch.arange(16, dtype=torch.float32).reshape(4, 4).requires_grad_()
    a, b = [c.losses(z, y, torch.arange(4), k)[1] for k in ("local", "cache")]
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(*[torch.autograd.grad(q, z)[0] for q in (a, b)])


def test_decision_boundaries():
    from grade_graph_normalization import decisions

    z = {
        (tag, k): {"incidence": v, "exact": 10}
        for tag, vs in (("all", (100, 102, 107)), ("novel", (1, 3, 6)))
        for k, v in zip(("joint", "local", "cache"), vs, strict=True)
    }
    cache, local = decisions(z)
    assert cache["full"] == cache["novel"] == 1 and not local["draw"]
    z["all", "cache"]["exact"] = 9
    z["novel", "cache"]["incidence"] = 5
    assert not decisions(z)[0]["draw"]
    z["all", "local"]["incidence"] = 108
    assert decisions(z)[1]["full"] == 1
