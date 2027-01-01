import json
from collections import Counter

from experiments.structure.grade_count_transitions import METRICS, identify, summarize


def test_missing_pair_and_loop():
    a, b = ("a", "a"), ("a", "b")
    before = Counter({a: 3})
    after = Counter({b: 2})
    assert identify(before, after, {a: 1, b: 0}) == [[0, 0, 2], [1, 3, 0]]
    assert identify(before, after, {a: 1}) is None


def test_keep_rejections_and_truncate_before_grading():
    order = [[[i, 1, 2]] for i in range(4)]
    base = dict.fromkeys(METRICS, 0)
    events = {json.dumps(a): {"failure": "infeasible"} for a in order[:3]}
    r = summarize(order, events, base, order[3], 0)
    assert (
        r["attempts"] == r["infeasible"] == 3
        and r["in_bank"] == 1
        and r["shortlist"] == r["added"] == 0
    )
    events[json.dumps(order[2])] = {
        **base,
        "incidence": 1,
        "changes": 1,
        "failure": "",
        "correct": 1,
    }
    r = summarize(order, events, base, order[2], 1)
    assert r["added"] == r["realized"] == 1 and r["beyond"] == r["joint"] == 0
