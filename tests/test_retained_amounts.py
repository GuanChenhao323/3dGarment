import pytest
from audit_ordered_instructions import annotated, rings

from experiments.structure.retained_amounts import classify, minimum


def components(values, truth=False):
    sizes = {}
    seams = []
    labels = {}
    ops = []
    for i, value in enumerate(values):
        a, b = (f"a{i}", 0), (f"b{i}", 0)
        sizes[a[0]] = sizes[b[0]] = 1
        seams.append((a, b, 0))
        labels[(a, b)] = ("gather", a, value, 100.0)
        ops.append(["gather", 0, value])
    return rings(
        annotated((sizes, seams), **({"truth": labels} if truth else {"ops": ops})),
        True,
    )


def test_restrictions_have_different_optima():
    a = components([1.2, 1.2])
    b = components([1.2, 1.7], True)
    d = minimum(a, b, {("a0", 0), ("b0", 0)})
    assert d == {"errors": 1, "after_new": 0, "after_retained": 0, "after_gather": 0}
    assert classify(d) == "either"
    assert classify(minimum(a, b, set())) == "only_retained"


def test_two_distinct_errors():
    a = components([1.2, 1.4])
    b = components([1.6, 1.7], True)
    d = minimum(a, b, {("a0", 0), ("b0", 0)})
    assert d["errors"] == 2 and classify(d) == "both"
    with pytest.raises(ValueError):
        minimum(a, b[:1], set())


def test_partition():
    from tests.test_plan_evidence_tables import read

    for v in read("retained_numbers"):
        assert (
            v["failed"]
            == v["direction"] - v["full"]
            == sum(v[k] for k in ("only_new", "only_retained", "either", "both"))
        )
        assert v["after_new_gain"] == v["only_new"] + v["either"]
        assert v["after_retained_gain"] == v["only_retained"] + v["either"]
        assert v["after_new"] + v["after_retained"] <= v["errors"]
