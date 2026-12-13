"""Public aggregate invariants, including the two distinct definitions of unseen."""

from itertools import pairwise

from score_screened_panels import report

from tests.test_completed_tables import rows


def test_connectivity_accounting():
    groups = {r["support"]: r for r in rows("generated_connectivity")}
    assert [
        groups[g]["n"] for g in ("all", "unseen_target", "unseen_output", "both")
    ] == [500, 111, 54, 28]
    for r in groups.values():
        assert r["rejected"] + r["selected_valid"] == r["n"]
        assert r["too_few"] + r["too_many"] + r["selected_count"] == r["selected_valid"]
        assert r["complete"] <= r["selected_partners"]
        for key in (
            "valid",
            "count",
            "degrees",
            "partners",
            "ordered",
            "runs",
            "exact",
        ):
            assert r["selected_" + key] <= r["beam_" + key]
        for mode in ("selected_", "beam_"):
            values = [
                r[mode + k]
                for k in (
                    "valid",
                    "count",
                    "degrees",
                    "partners",
                    "ordered",
                    "runs",
                    "exact",
                )
            ]
            assert all(x >= y for x, y in pairwise(values))


def test_capacity_accounting():
    caps = {(r["support"], r["scope"]): r for r in rows("connected_capacity")}
    assert len(caps) == 8
    for row in caps.values():
        levels = (
            [row["seen"]]
            + [row[f"upto{k}"] for k in range(5)]
            + [row["either"], row["n"]]
        )
        assert all(x <= y for x, y in pairwise(levels))
        assert row["beam"] <= row["either"] <= row["beam"] + row["upto4"]
    for scope in ("exact", "runs"):
        assert caps["unseen", scope]["n"] == 500 - caps["total", scope]["seen"]
    (access,) = rows("connected_access")
    assert access["n"] == caps["unseen", "exact"]["n"]
    assert (
        access["capped"]
        <= access["ordered"]
        <= access["relaxed"]
        <= access["reachable"]
        <= caps["unseen", "exact"]["upto4"]
    )
    assert access["whole"] <= access["reachable"]


def test_pool_overlap_retains_plain_hits():
    def case(*found):
        return {
            "unseen": True,
            "novel_runs": False,
            "pairs": 10,
            "results": {
                k: {
                    "exact": int(k in found),
                    "runs": int(k in found),
                    "size": 1,
                    "visited": 2,
                }
                for k in ("plain", "serial", "connected", "novel", "mask")
            },
        }

    data = report([case("plain", "serial"), case("mask"), case("serial"), case()])[
        "proposals.csv"
    ]
    r = next(r for r in data if r["support"] == "unseen" and r["method"] == "mask")
    assert (
        r["n"],
        r["exact"],
        r["merged_exact"],
        r["gain_exact"],
        r["loss_exact"],
    ) == (4, 1, 2, 1, 1)
