import numpy as np
from contour_dimensions import decision, factors, outline_assignment, proximity


def test_preserves_map_and_common_perimeter():
    a = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    f = factors([a, 2 * a], [a * [2, 4], a * 4], [1, 0])
    np.testing.assert_allclose(f["perimeter"].ravel(), [4, 1.5])
    np.testing.assert_allclose(f["rotated"].ravel(), [1.5, 4])
    np.testing.assert_allclose(f["common"], 7 / 3)
    np.testing.assert_allclose(f["box"], [[4, 4], [1, 2]])


def test_small_cost_gap_can_hide_large_target_difference():
    c = np.array([[10, 10.25], [10.25, 10]])
    part = [[[[(("a", "y"), ("b", "x"))]]]]
    base, m, gap = outline_assignment(part, ["a", "b"], ["x", "y"], c)
    assert gap == 0.5
    a = np.array([[0, 0], [1, 0]], float)
    n, p, t = proximity(base, m, [a, a], [a, a + [0, 20]])
    assert (n, p, t) == (2, 0, 20)


def test_preference_and_controls():
    rows = [
        {"support": "exact", "arm": k, "complete": z, "gain": 10, "loss": 5}
        for k, z in zip(
            ("common", "rotated", "perimeter", "box"), (9, 10, 11, 12), strict=True
        )
    ]
    rows.extend(
        {"support": "panel", "arm": k, "gain": 10} for k in ("perimeter", "box")
    )
    assert decision(rows, 23)["next"] == "perimeter"
    rows[1]["complete"] = 11
    assert decision(rows, 22) == {
        "perimeter": 0,
        "box": 1,
        "ambiguity": 0,
        "next": "box",
    }
    rows[3]["loss"] = 6
    assert decision(rows, 0)["next"] == "length"
