import math

import numpy as np
from dictionary_support import Samples
from fit_compact_commands import POLICIES, WIDTHS, select
from grade_compact_commands import Menu

from tests.test_plan_evidence_tables import read


def test_joint_training_coverage_against_explicit_search():
    rng = np.random.default_rng(777)
    for n in (1, 2, 19, 55):
        obs = np.log(1 + rng.integers([1, 11], [11, 71], (n, 2)) / 100)
        sizes = rng.integers(30, 300, (n, 2))
        entry = ([1, 5], np.median(obs, axis=0), n)
        s = Samples(entry, list(enumerate(obs)))
        result = select(s, sizes, block=2)
        for k in POLICIES:
            out = result[k]
            pick = [0]
            live = set(range(n))

            def covers(v, s=s, sizes=sizes):
                return {
                    i
                    for i, t in enumerate(s.values[1:])
                    if abs(t[0] - v[0]) * sizes[i, 0] / (1 + t[0]) <= 3
                    and abs(t[1] - v[1]) * sizes[i, 1] / t[1] <= 3
                }

            sets = [covers(v) for v in s.values]
            live -= sets[0]
            while len(pick) < 8:
                avail = [
                    i
                    for i in range(1, n + 1)
                    if all(not np.array_equal(s.values[i], s.values[j]) for j in pick)
                ]
                if not avail:
                    break
                winner = max(
                    avail,
                    key=lambda i, live=live, k=k, sets=sets: (
                        len(sets[i] & live) if k == "cover" else len(sets[i]),
                        len(sets[i]),
                        -i,
                    ),
                )
                pick.append(winner)
                live -= sets[winner]
            assert out["indices"] == [s.source(j) for j in pick]
            assert out["hits"] == [
                len(set().union(*(sets[i] for i in pick[:w]))) for w in WIDTHS
            ]


def test_exact_menu_budgets():
    vals = [1.2 + 0.1 * j for j in range(8)]
    ops = [[math.log(v)] for v in vals]
    m = Menu(([5], ops[0], 7), {"indices": list(range(-1, 7)), "logs": ops})
    assert [m.choose([("gather", None, x, 200)])[0] for x in vals] == [
        4,
        3,
        2,
        2,
        1,
        1,
        1,
        1,
    ]
    assert m.choose([("gather", None, 2.5, 200)])[0] == 0


def test_support_is_nested_and_preserves_unrestricted_ceiling():
    unrestricted = {
        (r["support"], r["mode"]): r for r in read("typed_dictionary_numbers")
    }
    rows = read("compact_command_capacity")
    index = {(r["support"], r["mode"], r["width"]): r for r in rows}
    assert len(index) == len(rows) == 40
    for (tag, mode, w), r in index.items():
        src = unrestricted[tag, mode]
        assert src["n"] == r["n"]
        assert src["median"] == r["median"] and src["vector"] == r["vector"]
        assert r["unknown"] == 0
        assert r["cover"] - r["popular"] == r["gain"] - r["loss"]
        for arm in POLICIES:
            assert r["median"] <= r[arm] <= r["vector"]
            if w == 1:
                assert r[arm] == r["median"]
            else:
                assert r[arm] >= index[tag, mode, w // 2][arm]
            if mode == "exact":
                assert r[arm] <= index[tag, "sewn", w][arm]
    train = read("compact_command_training")
    for r in train:
        assert r["n"] == 181942 and r["classes"] == 3207
        assert r["classes"] <= r["choices"] <= r["classes"] * r["width"]
