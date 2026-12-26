from experiments.structure import draw_height_curves as m
from tests.test_free_boundary_lengths import sample


def test_screen_and_trial():
    p, ops = sample()
    origin = {"status": "ok", "step": {"solution": None, "factor": 0.0}}
    cut = m.solver.failures(p)
    assert (
        m.attempt(p, [["gather", ("b", 0), ("a", 0), 4]], origin, cut)["status"]
        == "blocked"
    )
    result = m.attempt(p, ops, origin, cut)
    assert result["status"] == "tried" and all(
        result[k]["status"] == "accepted" for k in m.METHODS
    )
    q = m.solver.transform(p, result["flex"]["steps"][-1]["motion"], True)
    assert m.attempt(q, ops, origin, cut) == {"status": "satisfied"}
