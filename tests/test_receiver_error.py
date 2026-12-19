import numpy as np
import pytest
from reserve_receiver_error import excess, limits, refine

from sewable.check.seamline import seam_line_residual
from sewable.core.pattern import Pattern
from tests.test_refine_directed_ease import panel


def test_robust_step():
    p = Pattern("two", {"a": panel("a", 122), "b": panel("b", 100)}, [])
    cmd = ["gather", ("a", 0), ("b", 0), 1.2]
    tight, sa = refine(p, p, [cmd], "tight")
    reserve, sb = refine(p, p, [cmd], "reserve")
    assert sa == sb == "changed"
    assert reserve["after"] < reserve["before"]
    assert reserve["motion"] <= 10 and tight["motion"] <= 10
    assert reserve["motion"] > tight["motion"]
    cmd[-1] = 1.5
    assert refine(p, p, [cmd], "reserve") == (None, "ineligible")


@pytest.mark.parametrize("kind,p", [("gather", 1.1), ("gather", 1.35), ("ease", 1.05)])
def test_proxy_guarantee(kind, p):
    ease = kind == "ease"
    op = [kind, None, None, p - int(ease)]
    terms = limits(op, 100, "reserve")
    for t in np.linspace(p / 1.03, p / 0.97, 50):
        if t < (1 if ease else 1.1):
            continue
        for d in (90, 100, 110, 135, 140):
            actual = seam_line_residual(kind, d, 100, t - int(ease))
            assert actual <= excess(d, 100, terms) + 3 + 1e-8


def test_active_budget():
    p = Pattern("two", {"a": panel("a", 142), "b": panel("b", 80)}, [])
    q = p.copy()
    for name, s in (("a", 1), ("b", -1)):
        q.panels[name].vertices[:2, 0] += [10 * s, -10 * s]
        q.panels[name].sync_edges()
    op = ["gather", ("a", 0), ("b", 0), 1.2]
    assert refine(p, q, [op], "reserve")[0] is None
