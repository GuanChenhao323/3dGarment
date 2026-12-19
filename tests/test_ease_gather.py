import pytest
from audit_ease_gather import ALL, TYPES, bounds, compare, measure, select, tables

from sewable.check.seamline import seam_line_residual


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("rev", [True, False])
def test_interval(kind, rev):
    v = 1.1 if kind == "gather" else 1.08
    for y in (2, 100):
        a, b = bounds(kind, v, y, rev)
        for x in (0.1, max(a - 0.01, 0), a + 0.01, b - 0.01, b + 0.01):
            pair = (y, x) if rev else (x, y)
            assert (a <= x <= b) == (
                seam_line_residual(kind, *pair, v - (kind == "ease")) <= 3
            )


def test_touching():
    r = compare((1, 6), (6, 9))
    assert not r["disjoint"] and r["reference_extra"] and not r["prediction_extra"]
    assert compare((1, 2), (6, 8))["gap"]


class Drawing:
    def edge(self, key):
        self.value = 110 if key[0] == "A" else 100
        return self

    def length(self):
        return self.value


def test_donor():
    a, b = ["A", 0], ["B", 0]
    ref = ["gather", a, b, 1.10]
    assert measure(Drawing(), ref, ["ease", a, b, 0.09], 100)["both"]
    r = measure(Drawing(), ref, ["ease", b, a, 0.09], 100)
    assert r["reverse"] and r["only_reference"] and r["disjoint"]


def test_two_panels_one_seam():
    p = select(
        {
            "x": {"errors": [list(TYPES)]},
            "y": {"errors": [list(TYPES)]},
            "z": {"errors": [list(TYPES), ["ease", "seam_equal"]]},
        }
    )
    assert list(p) == ["x", "y"]
    a, b = ["A", 0], ["B", 0]
    row = dict(
        truth="ease",
        **measure(Drawing(), ["ease", a, b, 0.09], ["gather", a, b, 1.10], 100),
    )
    runs = {s: {"panels": p, "seams": {"0": row}} for s in ALL}
    t = tables([{"runs": runs, "unseen": False, "novel": False}], True)[
        "easeflip_scores.csv"
    ][0]
    assert t["panels"] == 2 and t["seams"] == t["designs"] == 1
