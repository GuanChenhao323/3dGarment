from types import SimpleNamespace

import pytest

from sewable.core.geometry import Line, QuadBezier
from sewable.pipeline.seam_sampling import plans, sampled


def sample_pair():
    curve = QuadBezier([0.0, 0.0], [50.0, 80.0], [100.0, 0.0])
    other = Line([0.0, 0.0], [curve.length() + 2.99, 0.0])
    a, b = ("a", 0), ("b", 0)
    edge = {a: curve, b: other}
    p = SimpleNamespace(
        panels={k[0]: SimpleNamespace(edges=[v]) for k, v in edge.items()},
        edge=edge.__getitem__,
        stitches=[SimpleNamespace(a=a, b=b, flip=True)],
    )
    return p, a, b


def test_discrete_equality():
    p, a, b = sample_pair()
    schedules = plans(p, [["seam_equal", a, b]], 25.0, 32)
    n = schedules["standard"][a]
    m = schedules["program"][a]
    assert m > n and m == schedules["curvature"][b]
    assert sampled(p.edge(b), m) - sampled(p.edge(a), m) <= 3
    assert all(sampled(p.edge(b), i) - sampled(p.edge(a), i) > 3 for i in range(n, m))


def test_no_relabeling_or_truncation():
    p, a, b = sample_pair()
    no = plans(p, [["seam_equal", a, b]], 25.0, 1)
    assert no["program"] == no["standard"]
    src = plans(p, [["gather", a, b, 1.5]])
    assert src["program"] == src["standard"]
    with pytest.raises(ValueError):
        plans(p, [])
