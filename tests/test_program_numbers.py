import csv
from pathlib import Path

import pytest
from check_program_number_fit import coverage, first_hit
from fit_program_numbers import addresses, ranking
from grade_program_numbers import stage, support
from program_number_sources import candidates


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="utf8"
    ) as f:
        return list(csv.DictReader(f))


def test_directed_candidates():
    a, b = ["a", 0], ["b", 1]
    x = ["gather", a, b, 1.5]
    y = ["gather", b, a, 1.4]
    z = ["gather", a, b, 1.3]
    (item,) = candidates(
        [x], [z], {"length": [y], "procedure": [z]}, [[y], [z]]
    ).values()
    assert item["local"] == {"own": 1.5, "ratio": 1.3, "floor": 1.1, "procedure": 1.3}
    assert item["peer"] == [1.3]
    request = ["gather", a, 1.305, 200]
    result = support(item, request)
    assert result["local"] == 1 and result["own"] == 0
    assert first_hit(item, [[1.5, 31], [1.3, 2]], request) == 2
    with pytest.raises(ValueError):
        first_hit(item, [], ["gather", b, 1.305, 200])
    with pytest.raises(ValueError):
        candidates([x], [y], {}, [])


def test_direction_flip_and_specificity():
    a, b = ["a", 0], ["b", 1]

    def key(n, f, rev):
        g = {
            "panels": [{"name": "a", "edges": [1] * n}, {"name": "b", "edges": [1, 2]}],
            "stitches": [[a, b, f]],
        }
        [(_k, _v, keys)] = list(
            addresses(g, [["ease", *([b, a] if rev else [a, b]), 0.1]])
        )
        return keys

    orig = key(4, 0, False)
    assert orig["named"] == key(5, 0, False)["named"]
    assert orig["exact"] != key(5, 0, False)["exact"]
    assert orig["named"] != key(4, 1, False)["named"]
    assert orig["named"] != key(4, 0, True)["named"]
    assert ranking({1.3: 1, 1.9: 2, 1.1: 1}) == [[1.9, 2], [1.1, 1], [1.3, 1]]


def test_rank_zero_means_absent():
    for local, j, h, ok in [
        (0, 0, 0, False),
        (0, 1, 1, True),
        (0, 6, 5, False),
        (0, 6, 0, True),
        (1, 0, 1, True),
    ]:
        assert coverage({"local": local, "ranks": {"exact": j}}, "exact", h) == ok


def test_blocked_precedes_other_failures():
    s = {
        "failed": 0,
        "full_rule": 1,
        "directed": 0,
        "over": 1,
        "t1_fail": 1,
        "t2": 0,
        "stable": 0,
        "joint": 0,
    }
    assert stage(True, s) == "blocked"
    assert stage(False, s) == "residual"
    with pytest.raises(ValueError):
        stage(True, {**s, "directed": 1})
    with pytest.raises(ValueError):
        stage(False, {**s, "joint": 1})


def test_number_support_consistency():
    rows = {r["support"]: r for r in read("number_support")}
    a = rows["miss"]
    assert (
        sum(
            int(a[k])
            for k in ("blocked", "residual", "cut", "t2", "rematch", "success")
        )
        == int(a["n"])
        == 29
    )
    assert int(a["n"]) == int(rows["solved"]["n"]) + int(rows["not_solved"]["n"])
    assert rows["roles"]["hundredths"] == rows["roles"]["n"] == "96"
    assert rows["unreachable"]["own_joint"] == "0"
    blocks = [x for x in read("program_blocked_seams") if x["support"] == "miss"]
    assert blocks[0]["designs"] == a["blocked"] == "14"
    assert int(blocks[0]["seams"]) == sum(int(r["seams"]) for r in blocks[1:]) == 34
    assert blocks[0]["ref_failed"] == "0"
    for r in read("program_training_numbers"):
        assert (
            int(rows[r["support"]]["local"])
            <= int(r["mode"])
            <= int(r["five"])
            <= int(r["any"])
            <= int(r["n"])
        )
