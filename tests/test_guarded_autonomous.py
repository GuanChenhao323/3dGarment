import numpy as np
from paired8_transfer import reconstruct
from paired_program_peers import solve

from experiments.structure import guarded_autonomous as ga
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern


def sample(width):
    panels = {}
    for k, point in (("a", [80.0, 60.0]), ("b", [width, 0.0])):
        v = np.array([[0.0, 0.0], point, [0.0, 150.0]])
        pairs = [(0, 1), (1, 2), (2, 0)]
        panels[k] = Panel(k, v, pairs, [Line(v[i], v[j]) for i, j in pairs])
    p = Pattern("sample", panels, [])
    return p, solve(p, [["seam_equal", ["a", 0], ["b", 0]]])


def test_keep_without_trials():
    for width, state in [(100, "satisfied"), (10, "excluded")]:
        p, v = sample(width)
        assert ga.choose(p, v, True)["state"] == state
    assert ga.choose(p, {"status": "solver_failed"}) == {"state": "solver_failed"}


def test_guard_and_reconstruct(monkeypatch):
    p, v = sample(64)
    r = ga.choose(p, v, True)
    assert r["state"] == "changed"
    q, ops = reconstruct(p, r, "solution")
    assert ga.sh.worst(q, ops) <= 3 and r["solution"]["motion"] <= 10.000001
    assert r["trials"]["raw"]["first"]["peak"] > 3
    monkeypatch.setattr(ga, "failures", lambda p: {"problem": 1})
    z = ga.choose(p, v)
    assert z["state"] == "retained" and "solution" not in z


def test_promotion():
    d = dict.fromkeys(ga.METRICS, 0)
    d.update(joint=3, iou_ppm=-500000)
    assert ga.promote(d, 500)
    for k, x in {
        "joint": 2,
        "harm": 1,
        "t1_fail": 1,
        "t2": -1,
        "verified": -1,
        "iou_ppm": -500001,
        "f1_ppm": -500001,
    }.items():
        assert not ga.promote({**d, k: x}, 500)
