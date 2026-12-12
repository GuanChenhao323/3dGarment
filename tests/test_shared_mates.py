import copy
import sys
from collections import Counter
from pathlib import Path

from tests.test_edge_program import sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from learn_shared_mates import events, forecast, train


def repeated():
    obj = sample("program")
    _a, b = obj["panels"]
    c = copy.deepcopy(b)
    c["name"] = "c"
    for p in (b, c):
        p["verts"] = [[0, 0], [125, 0], [125, 125], [0, 125]]
    obj["panels"].append(c)
    obj["meta"].update(n_panels=3, n_stitches=3)
    obj["stitches"] = [
        [["a", 0], ["b", 0], 1],
        [["a", 1], ["c", 1], 1],
        [["a", 2], ["c", 2], 1],
    ]
    obj["relations"] = [["gather", 1, 1.25]] * 3
    return obj


def test_commit_after_panel_only():
    obj = repeated()
    a, b, c = list(events(obj))
    assert not a[2] and len(b[2]) == len(c[2]) == 1
    assert b[2] == c[2]
    model = train([obj] * 8, Counter())
    x, _, past = b
    values, used = forecast(model, x, [(past[0][0], 1.5)])
    assert values == {"direct": 125, "geometric": 150, "shared": 150}
    assert used == {"geometric": 1, "shared": 1}
    obj["panels"][-1]["verts"][1][0] = 280
    obj["relations"] = [0, 0, 0]
    x2, _, p2 = list(events(obj))[1]
    assert x == x2 and p2[0][:2] == past[0][:2]


def test_minimum_support_and_independent_masks():
    obj = repeated()
    assert not train([obj] * 7, Counter())[1]
    obj["relations"] = [0, 0, 0]
    links = train([obj] * 8, Counter())[1]
    assert len(links) == 2 and all(k == "geometric" for k, _ in links)


def test_rollout_does_not_have_access_to_earlier_target_lengths():
    from roll_mate_length import evaluate, rollout

    obj = repeated()
    model = train([obj] * 8, Counter())
    a, b, c = list(events(obj))
    first, second, third = rollout(model, [[a[0]], [b[0], c[0]]])
    assert first["shared"] == (125, 0)
    assert second["shared"] == third["geometric"] == (125, 1)
    obj["panels"][1]["verts"][1][0] = 300
    modified = list(events(obj))
    assert modified[1][2][0][1] == 3
    assert evaluate(model, obj)["all"]["rule_roll_both"] == 2
