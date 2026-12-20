import random
from fractions import Fraction
from itertools import combinations

from bound_default_gather import minimum, switches, thresholds, valid
from bound_monotone_gathers import MIN
from plot_contour_audit import ROOT, read
from plot_monotone_gathers import figure


def test_cover_exhaustive():
    rng = random.Random(187)
    for _ in range(80):
        cases = [
            tuple(sorted([Fraction(rng.randint(11, 20), 10) for j in range(2)]))
            for i in range(7)
        ]
        answers = sorted({b for a, b in cases})
        n = next(
            k
            for k in range(8)
            if any(
                all(a == MIN or any(a <= v <= b for v in vals) for a, b in cases)
                for vals in combinations(answers, k)
            )
        )
        assert len(minimum(cases)) == n
    assert minimum([(MIN, 2), (2, 3), (3, 4)]) == [3]


def test_threshold_tie_and_opposing_cuts():
    a, b, c = (0, Fraction(1)), (0, Fraction(2)), (0, Fraction(3))
    tie = [(a, MIN, MIN), (a, 2, 2)]
    assert not any(switches(tie)["pass"])
    assert valid([(a, MIN, MIN), (b, 2, 2)], a)
    groups = [
        {"assignments": [{"scores": {"ratio": switches([(lo, MIN, MIN), (hi, 2, 2)])}}]}
        for lo, hi in ((a, b), (b, c))
    ]
    assert thresholds(groups, "ratio") == (2, 1, 1)


def test_curves_and_covers():
    rows = read("context_limits")
    assert len(rows) == 14
    idx = {(r["subset"], r["method"]): r for r in rows}
    for r in rows:
        assert int(r["raw"]) <= int(r["shared"]) <= int(r["individual"])
    for r in read("monotone_gathers"):
        if (
            r["reader"] == "shape"
            and r["source"] == "generated"
            and r["ease"] == "fixed"
        ):
            assert all(
                idx[r["subset"], "ratio"][k] == r[k]
                for k in ("individual", "shared", "kept_max")
            )
    for r in read("defaults_levels"):
        assert int(r["one_or_less"]) == int(r["zero"]) + int(r["one"])
        assert int(r["eligible"]) == sum(
            int(r[f]) for f in ("zero", "one", "two", "three", "more")
        )
    for r in read("defaults_switches"):
        assert (
            int(r["fixed"])
            <= int(r["shared"])
            <= int(r["personal"])
            <= int(r["one_or_less"])
        )
        if r["subset"] != "other":
            assert int(r["personal"]) <= int(
                idx[r["subset"], r["method"]]["individual"]
            )
    assert (ROOT / "paper/monotone_gathers.svg").read_text(encoding="utf8") == figure()
