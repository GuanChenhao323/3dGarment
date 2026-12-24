from compare_visible_repairs import pair

from experiments.structure.audit_gather_locations import location


def test_both_sides_and_wraparound():
    g = pair(("A", 0), ("B", 1))
    end = pair(("A", 5), ("B", 4))
    other = pair(("A", 3), ("B", 3))
    right = pair(("A", 2), ("B", 2))
    links = [(*k, 0) for k in (g, end, other, right)]
    assert location({"A": 6, "B": 6}, links, {g}) == {
        g: "direct",
        end: "adjacent",
        right: "adjacent",
        other: "other",
    }
    assert set(location({"A": 6, "B": 6}, links, set()).values()) == {"other"}
