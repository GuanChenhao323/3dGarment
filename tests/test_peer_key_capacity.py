from itertools import combinations
from pathlib import Path

from peer_amount_pairs import compare
from peer_key_capacity import certificate
from peer_key_refinement import skeleton
from plot_contour_audit import read
from plot_peer_bounds import figure
from program_peer_tables import conflict


def test_field_agreement_does_not_require_common_types():
    x = {"target": {"a": ["seam_equal", None, None, 100]}, "original": {"a": [1, None]}}
    y = {"target": {"a": ["gather", "x", 1.5, 100]}, "original": {"a": [0, 1.1]}}
    z = compare(x, y, "original")
    assert z["kind_pairs"] == z["conflict_failed"] == 1
    assert z["value_pairs"] == z["outside_failed"] == 0


def test_certified_maximum_with_multiple_conflict_causes():
    vertices = [
        {"s": x}
        for x in (
            ["seam_equal", None, None, 100],
            ["gather", "x", 1.2, 100],
            ["gather", "x", 1.23, 100],
            ["gather", "x", 1.27, 100],
            ["gather", "y", 1.27, 100],
            ["ease", "x", 0.3, 100],
        )
    ]
    for level, banned in (
        ("kind", {"kind"}),
        ("side", {"kind", "donor"}),
        ("correct", {"kind", "donor", "value"}),
    ):

        def can_share(u, v, banned=banned):
            return conflict(u["s"], v["s"]) not in banned

        best = max(
            k
            for k in range(7)
            if any(
                all(can_share(u, v) for u, v in combinations(t, 2))
                for t in combinations(vertices, k)
            )
        )
        res = certificate(vertices, level)
        assert len(res["selected"]) == best
    assert certificate([], "side") == {"pairs": 0, "selected": [], "proof": {}}


def test_panels_exclude_numeric_coordinates():
    assert skeleton({"a": [1, 1.0, True, "line"]}) == {"a": [None, None, True, "line"]}


def test_peer_capacity_tables():
    t = {(r["support"], r["key"], r["level"]): r for r in read("peer_key_refinement")}
    assert len(t) == 24
    for r in read("peer_key_capacity"):
        if r["support"] == "repeat":
            z = t["repeat", "graph", r["level"]]
            assert all(z[k] == v for k, v in r.items())
        assert int(r["procedure"]) <= int(r["ceiling"]) <= int(r["n"])
        assert int(r["emitted"]) - int(r["unavoidable_loss"]) <= int(r["ceiling"])
    for r in read("peer_amount_pairs"):
        x = {k: int(v) for k, v in r.items() if k != "method"}
        assert (
            x["full"] + x["conflict_failed"] + x["outside_failed"] - x["both_failed"]
            == x["pairs"]
            == 41
        )
        assert (
            x["ordered"] + x["ties"] + x["reversed"]
            == x["gather"] + x["ease"]
            == sum(x[f"hits_{j}"] for j in range(3))
        )
    assert Path("paper/peer_bounds.svg").read_bytes() == figure().encode()
