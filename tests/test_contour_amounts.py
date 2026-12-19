import numpy as np
import pytest
from fit_contour_amounts import Bank, Pool, groups


def test_donor_and_backoff():
    a = (0, ["a", "b", "c"], 0, False)
    b = (1, ["a", "b", "c"], 0, False)
    assert list(groups(a, "gather", 0)) == list(groups(b, "gather", 1))
    c = (0, ["x", "z", "c"], 1, False)
    bank = Bank([(a, "gather", 0, 1.2, 120, 100), (a, "gather", 1, 1.6, 160, 100)])
    assert bank.select(b, "gather", 1, 120, 100) == (0, (1.2, 1.2))
    assert bank.select(c, "gather", 1, 120, 100) == (2, (1.2, 1.2))
    assert bank.select((*c[:3], True), "gather", 0, 120, 100)[0] == 3


def test_weighted_and_constant():
    p = Pool([(1.1, 110, 100)] * 3 + [(2.0, 200, 100)], "gather")
    assert p.choose(200, 100) == (1.1, 2.0)
    assert p.choose(110, 100) == (1.1, 1.1)
    assert Pool([(0.0, 10, 0), (0.25, 10, 0)], "ease").choose(10, 0) == (0.0, 0.0)
    with pytest.raises(ValueError):
        p.choose(0, float("nan"))


@pytest.mark.parametrize("kind", ["ease", "gather"])
def test_brute_force(kind):
    rng = np.random.default_rng(680)
    for n in (1, 21, 72):
        t = rng.uniform(0, 0.32, n) + (1.1 if kind == "gather" else 0.0)
        d, r = rng.uniform(80, 230, (2, n))
        pool = Pool(list(zip(t, d, r, strict=True)), kind)
        w = np.exp(-0.5 * (((d - 140) / 14.2) ** 2 + ((r - 120) / 13.6) ** 2))

        def best(weights, t=t, r=r):
            def score(x):
                ok = r * abs(x - t) <= 3 * (t + int(kind == "ease"))
                return (-weights[ok].sum(), abs(x - np.median(t)), x)

            return min(t, key=score)

        assert pool.choose(140, 120) == (best(np.ones(n)), best(w))


def test_preserve_donor_order_and_match_by_name():
    from types import SimpleNamespace

    from fit_stitch_address_table import addresses
    from project_contour_amounts import choose

    a, b = ["p", 0], ["q", 1]
    obj = {
        "stitches": [[a, b, 0], [["p", 1], ["q", 0], 1]],
        "panels": [{"name": p, "edges": [1, 2]} for p in ("p", "q")],
    }
    bank = Bank([(next(addresses(obj)), "gather", 1, 1.2, 120, 100)])
    pattern = SimpleNamespace(
        edge=lambda endpoint: SimpleNamespace(
            length=lambda: 100 if endpoint[0] == "p" else 120
        )
    )
    ops = [["seam_equal", ["q", 0], ["p", 1]], ["gather", b, a, 1.6]]
    x, used = choose(pattern, obj, ops, bank)
    assert used == [1, 0, 0, 0]
    assert x["contour"] == x["frequency"] == [ops[0], ["gather", b, a, 1.2]]
    assert ops[1][-1] == 1.6
