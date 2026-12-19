from types import SimpleNamespace

import pytest
from audit_request_transfer import sign_test, stage, trace


@pytest.mark.parametrize(
    "k,p,t,x,y", [("gather", 1.2, 1.18, 122, 100), ("ease", 0.09, 0.08, 112, 100)]
)
def test_gap(k, p, t, x, y):
    own, ref, raw, delta = sign_test(k, p, t, x, y)
    assert own < 3 < ref
    assert raw + delta == pytest.approx(ref)
    a, b = ["x", 0], ["y", 0]
    q = SimpleNamespace(
        edge=lambda e: SimpleNamespace(length=lambda: x if e[0] == "x" else y)
    )
    z = trace(q, [k, a, b, p], [k, a, t, 100])
    assert z["cause"] == "gap" and z["correct"] == 1


def test_wrong_direction_and_stages():
    a, b = ["x", 0], ["y", 0]
    q = SimpleNamespace(
        edge=lambda e: SimpleNamespace(length=lambda: 122 if e[0] == "x" else 100)
    )
    assert trace(q, ["gather", b, a, 1.2], ["gather", a, 1.18, 100])["cause"] == "role"
    assert sign_test("ease", 0.1, 0.2, 96, 100)[:2] == (4, 4)
    s = {"complete": 1, "full_rule": 1, "own": 1, "t1_fail": 1, "t2": 0, "verified": 0}
    assert stage(s, False) == "transfer"
    assert stage(s, True) == "cut"
