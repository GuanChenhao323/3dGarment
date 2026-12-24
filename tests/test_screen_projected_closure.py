import pytest

from experiments.structure import screen_projected_closure as s


def test_before_and_after():
    z = {"before": {"rms": 20, "cut": 0, "bad": 0}}
    assert s.hit(z, 20, "before") == 1 and s.hit(z, 0) == 0
    z["after"] = {**z["before"], "rms": 21}
    assert s.hit(z, 20) == 0 and s.hit(z, 0) == 1
    for k in ("bad", "cut"):
        z["after"] = {**z["before"], k: 1}
        assert not s.hit(z, 0)


def test_retention_requires_both_contrasts():
    z = {"predicted": 60, "equal": 49, "shift": 59, "late": 56, "late_equal": 48}
    assert s.decision(z) == {"net": 11, "survives": 1, "early_net": 4, "late_net": 8}
    assert not s.decision({**z, "shift": 60})["survives"]
    assert not s.decision({**z, "equal": 50})["survives"]


def test_saved_grade():
    z = {"rms": 13.1, "cut": 0, "bad": 2}
    v = {"rms": 13.1, "cut": 0, "over": {"bad": 2}}
    s.check(z, v)
    for k, value in z.items():
        with pytest.raises(ValueError, match="initial"):
            s.check({**z, k: value + 1}, v)


def test_endpoints():
    from types import SimpleNamespace

    import numpy as np

    p = SimpleNamespace(
        edge=lambda u: SimpleNamespace(start=np.array([u, 1]), end=np.array([u, 2]))
    )
    assert s.endpoints(p, [3, 4]).tolist() == [[3, 1], [3, 2], [4, 1], [4, 2]]
