from fractions import Fraction

from bound_gather_ties import cover, groups
from plot_contour_audit import read


def test_ordered_panel_groups():
    mate = {
        ("u", 0): ("v", 0),
        ("u", 1): ("v", 1),
        ("v", 2): ("u", 2),
        ("u", 3): ("z", 0),
    }
    names = groups(mate, mate)
    for k, n in (
        ("garment", 1),
        ("component", 1),
        ("donor", 2),
        ("receiver", 3),
        ("pair", 3),
        ("stitch", 4),
    ):
        assert len({r[k] for r in names.values()}) == n
    assert names["u", 0]["pair"] != names["v", 2]["pair"]
    assert names["u", 0]["pair"] == names["u", 1]["pair"]


def test_tie_intersection():
    lo = Fraction(11, 10)
    intervals = {0: (lo, 2), 1: (2, 3), 2: (lo, lo)}
    assert cover(intervals, {0: 0, 1: 0, 2: 0}) is None
    assert cover(intervals, {0: 0, 1: 0, 2: 1}) == 1
    assert cover({}, {}) == 0


def test_coverage_and_reduction():
    data = read("gathertie_coverage")
    assert len(data) == 18
    by_subset = {r["subset"]: r for r in read("defaults_levels")}
    for subset, prev in by_subset.items():
        g = {r["group"]: r for r in data if r["subset"] == subset}
        assert g["stitch"]["covered"] == prev["eligible"]
        assert g["stitch"]["one_or_less"] == prev["one_or_less"]
        assert int(g["stitch"]["two_or_less"]) == int(prev["one_or_less"]) + int(
            prev["two"]
        )
        for x, y in [
            ("garment", "component"),
            ("component", "donor"),
            ("component", "receiver"),
            ("donor", "pair"),
            ("receiver", "pair"),
            ("pair", "stitch"),
        ]:
            for k in (
                "groups",
                "covered",
                "one_or_less",
                "two_or_less",
                "three_or_less",
            ):
                assert int(g[x][k]) <= int(g[y][k])
        for r in g.values():
            assert (
                int(r["default"])
                <= int(r["one_or_less"])
                <= int(r["two_or_less"])
                <= int(r["three_or_less"])
                <= int(r["covered"])
                <= int(r["eligible"])
            )
