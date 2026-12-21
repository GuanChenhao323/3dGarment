from collections import Counter

import pytest

from experiments.structure import grade_substitutions as g


def test_gate_and_paired_changes():
    rows = [
        {"val": {"star": {"k": a}, "joint": {"k": b}}}
        for a, b in [(1, 1), (1, 0), (0, 1), (0, 1)]
    ]
    assert g.paired(rows, "val", "joint", "k") == {"k_gain": 2, "k_loss": 1}
    summary = [{"support": "all", "method": m, "graph": 412} for m in ("joint", "star")]

    def result(j=17, s=11, p=16, t=16, loss=0):
        return g.decision(
            summary,
            [
                {"method": m, "graph": h, "oriented": o, "common_loss": loss}
                for m, h, o in [
                    ("star", 15, 10),
                    ("joint", j, s),
                    ("pair", p, 10),
                    ("shift", t, 10),
                ]
            ],
        )

    assert result() == {"advance": 1, "neighborhood": 1, "stop": 0}
    assert (
        not result(loss=1)["advance"]
        and not result(j=16)["advance"]
        and not result(t=17)["advance"]
    )
    assert not result(p=18)["neighborhood"] and result(s=10)["stop"]
    summary[0]["graph"] -= 1
    assert not result()["advance"]


@pytest.mark.parametrize("old,new,expected", [(1, 2, True), (1, 3, False)])
def test_reachable_repeats(old, new, expected):
    k = ("a", "b")
    src = [g.x.pack(set(k), Counter({k: old}))]
    v = g.ceiling(src, {k: [0, 1, 2]}, (set("xy"), Counter({("x", "y"): new})))
    assert v["count"] and bool(v["candidate"]) == expected
    assert not g.ceiling(src, {k: [0, 1, 2]}, (set("x"), Counter({("x", "x"): 2})))[
        "count"
    ]


def test_empty_first_outputs():
    t = (set("ab"), Counter({("a", "b"): 1}))
    stats, hits = g.check({"joint_first": [], "joint": [g.x.pack(*t)]}, t)
    assert not hits["joint_first"] and not any(stats["joint_first"].values())
    assert len(hits["joint"]) == 1 and stats["joint"]["graph"] == 1


def test_exact_size():
    pools = {"star": [1, 2, 3], **{m: [1, 2, 4, 5] for m in g.model.METHODS}}
    a = g.matched(pools)
    assert a["joint_matched"] == [1, 2, 4] and len(a["joint_matched"]) == len(
        pools["star"]
    )
    assert a["shift"] == pools["shift"]
