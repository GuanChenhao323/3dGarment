import numpy as np
from audit_ordered_instructions import annotated, rings
from ordered_correspondence import minima, witness


def graphs():
    x = (0, 0)
    y = (1, 0)
    d = ({0: 4, 1: 4}, [(x, y, 0)])
    a = rings(annotated(d, ops=[("gather", 0, 1.5)]), False)
    b = rings(annotated(d, truth={(x, y): ("gather", y, 1.5, 100)}), False)
    return a, b


def cost(v):
    ids = {0: 0, 1: 1}
    return {
        "source": ids,
        "target": ids,
        "panels": ids,
        "cost": np.array([[0, v], [v, 0]]),
    }


def test_direction_can_have_positive_price_or_be_tied():
    a, b = graphs()
    for x in (0.0, 2.0):
        s, c, f = minima(a, b, cost(x))
        assert s[0] == 0 and c[0] == 2 * x and c[1] == {0: 1, 1: 0}
        assert f is None


def test_swapping_components_is_globally_one_to_one():
    d = ({0: 3, 1: 3}, [])
    g = rings(annotated(d, ops=[]), False)
    geom = cost(1.0)
    geom["cost"] = np.array([[3.0, 4.0], [0.0, 0.0]])
    s, c, f = minima(g, list(reversed(g)), geom)
    assert s[0] == c[0] == f[0] == 0
    assert c[1] == geom["panels"]


def test_root_fixes_mapping():
    a, b = graphs()
    assert witness(a[0], b[0], (0, 0), (1, 0))[1]
    assert not witness(a[0], b[0], (0, 0), (0, 0))[1]
    assert witness(a[0], b[0], (0, 0), (1, 1)) is None
