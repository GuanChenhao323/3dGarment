import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from predict_port_stream import refill
from score_port_stream import ALL, evaluate, summarize, topology
from train_port_stream import Plan


def test_runs_survive():
    a = [FREE] * 4 + [NEXT, OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    p = {"actions": a, "status": "ok"}
    dense = topology(p)
    assert list(dense[0].values()) == [4, 3, 3]
    z = refill(
        Plan(3, True).eval(),
        torch.zeros((2, 3)),
        [{"actions": [], "status": "limit"}, p],
        True,
    )
    assert topology(z[0]) is None
    assert evaluate(topology(z[1]), dense)["oriented"] == 1


def test_failure_in_denominator():
    t = topology({"actions": [OPEN, CLOSE, FREE, END], "status": "ok"})
    rows = [
        {
            "rank": i + 1,
            "group": "seen",
            "unseen": 0,
            **{m: evaluate(t if i else None, t) for m in ALL},
        }
        for i in range(2)
    ]
    table, tests = summarize(rows)
    assert all(r["n"] == 2 and r["exact"] == 1 for r in table)
    assert all(r["tied"] == 2 for r in tests)
