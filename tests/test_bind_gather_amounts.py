import sys
from pathlib import Path

import pytest

from tests.test_edge_program import sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bind_gather_amounts import estimate, fit, groups, role, update


def ops():
    return [["gather", ["a", i], ["b", i], 1.6] for i in range(3)]


def test_inverse_median():
    x = [(120, 100), (150, 100), (200, 100)]
    assert estimate(x, 1.9) == pytest.approx(1.5)
    assert estimate([(120, 100), (120, 80)], 1.4) == pytest.approx(1.4)
    assert estimate([(98, 101)], 1.3) == 1.1
    assert estimate([(0, 100)], 1.3) == 1.3


def test_bindings_need_distinct_values_and_support():
    def example(r):
        g = sample("program")
        g["relations"] = [["gather", 0, r]] * 3
        return g

    assert not fit([example(1.4)] * 10)["program"]
    assert not fit([example(1.3 + i * 0.01) for i in range(7)])["program"]
    links = fit([example(1.3 + i * 0.01) for i in range(8)])
    assert len(links["program"]) == 3 and not links["geometry"]


def test_donor_exclusion_and_complete_linkage():
    a, b, c = map(role, ops())
    links = {"program": {(a, b), (b, c)}}
    assert groups([c, b, a], links["program"]) == [[a, b], [c]]
    lengths = {a: (175, 100), b: (125, 100), c: (150, 100)}
    out = update(ops(), lengths, links, "program_peers")
    assert out[0][3] == 1.25
    lengths[a] = (1500, 15)
    assert update(ops(), lengths, links, "program_peers")[0][3] == 1.25
    assert update(ops(), lengths, links, "self")[0][3] == 100
    shared = update(ops(), lengths, links, "program_shared")
    assert shared[1][3] == shared[0][3] and shared[2][3] == 1.6


def test_unchanged_denominators_and_independent_violations():
    from summarize_bound_amounts import COUNTS, check

    ref = dict.fromkeys(COUNTS, 0)
    ref.update(
        matched=3,
        called=2,
        eligible=1,
        gather=2,
        before=2,
        over=1,
        fixed=1,
        gather_over=1,
        motion_um=10000,
    )
    base = {"matched": "3", "over": "2", "complete": "0", "ceiling": "0"}
    top = {"same_exact": "1"}
    check(ref, ref, base, top)
    check(dict(ref, over=0, fixed=2, gather_fixed=1, gather_over=0), ref, base, top)
    for bad in [
        {"close": 2},
        {"eligible": 0},
        {"gather_over": 0},
        {"directed": 1},
        {"over": 0},
        {"motion_um": 10001},
    ]:
        with pytest.raises(ValueError):
            check({**ref, **bad}, ref, base, top)


def test_error_partition_and_compressed_trace():
    from attribute_bound_amounts import classify, failed

    op = ops()[0]
    rev = [op[0], op[2], op[1], op[3]]
    eq = ["seam_equal", *op[1:3]]
    ease = ["ease", *op[1:]]
    assert [classify(t, op) for t in (op, rev, eq, ease)] == [
        "oriented",
        "reverse",
        "false_equal",
        "false_ease",
    ]
    assert classify(op, eq) == "missed" and classify(ease, eq) == "other"
    assert failed({"a": {"bad": [1, 2]}, "b": {"same_as": "a"}}, "b") == {1, 2}
    with pytest.raises(ValueError):
        failed({"a": {"same_as": "a"}}, "a")
