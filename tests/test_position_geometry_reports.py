from experiments.structure import check_position_archives as merged
from experiments.structure import grade_position_drawings as original
from experiments.structure.restrict_positions import restrict
from tests.test_plan_evidence_tables import read


def test_restrict_to_joint_support():
    y = [(0, 1), (0, 2), (1, 0), (2, 0)]
    assert restrict(y, [4, 3, 5, 1], (1, 2)) == (1, 0)
    assert restrict(y, [1, -2, 3, -1], (0, 0)) == (1, 0)
    assert restrict(y, [1, 1, 1, 1], (2, 0)) == (2, 0)
    rows = read("restricted_positions")
    assert len(rows) == 12
    for r in rows:
        assert r["after"] - r["before"] == r["gain"] - r["loss"]
        if r["support"] == "inside" and r["method"] == "restricted":
            assert not (r["gain"] or r["loss"])
        if r["support"] == "all":
            parts = [
                v
                for v in rows
                if v["metric"] == r["metric"]
                and v["method"] == r["method"]
                and v["support"] != "all"
            ]
            for k in ("n", "same_as_joint", "before", "after", "gain", "loss"):
                assert r[k] == sum(p[k] for p in parts)


def test_results_and_deltas():
    for prefix, decide, num, comparisons in (
        ("position", original.decision, 40, 500),
        ("paired", merged.gate, 60, 250),
    ):
        scores = {
            (r["support"], r["layout"], r["method"]): r
            for r in read(prefix + "_drawings")
        }
        assert len(scores) == num
        assert read(
            ("paired_position" if prefix == "paired" else prefix) + "_drawing_gate"
        ) == [decide(scores)]
        for (tag, m, mode), r in scores.items():
            assert (
                sum(
                    r[k]
                    for k in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                )
                == r["n"]
            )
            assert (
                r["exact_joint"]
                <= r["joint"]
                <= r["verified"]
                <= r["strict"]
                <= r["complete"]
                <= r["valid"]
            )
            assert r["strict"] <= r["t2"] <= r["valid"]
            assert r["exact_joint"] <= r["exact_verified"] <= r["verified"]
            assert r["joint"] <= min(r["full_rule"], r["self_pass"])
            assert 0 <= r["peak_um"] <= (0 if mode == "raw" else 10000)
        pairs = read(prefix + "_drawing_pairs")
        assert len(pairs) == comparisons
        for r in pairs:
            t, k = r["support"], r["metric"]
            a = scores[t, r["layout"], r["method"]]
            b = scores[t, r["other_layout"], r["baseline"]]
            assert a["n"] == b["n"] >= r["rise"] + r["fall"]
            if k.endswith("_ppm"):
                assert abs(a[k] - b[k] - r["delta_ppm"]) <= 1
            else:
                assert a[k] - b[k] == r["rise"] - r["fall"]
                assert round(1e6 * (a[k] - b[k]) / a["n"]) == r["delta_ppm"]
        effects = read(prefix + "_effects")
        for metric in {r["metric"] for r in effects}:
            part = [r for r in effects if r["metric"] == metric]
            assert sum(r["n"] for r in part) == (176 if prefix == "position" else 36)
            if prefix == "paired":
                assert sum(r["n"] for r in part if r["contour_delta"] == 1) == 6
                assert sum(r["n"] for r in part if r["outside"]) == 21
                assert all(
                    r["gain"] - r["loss"] == r["after"] - r["before"] for r in part
                )
            change = next(
                r
                for r in pairs
                if r["metric"] == metric
                and r["support"] == "all"
                and r["method"] == r["baseline"] == "program"
                and r["other_layout"] in ("separate", "source")
            )
            assert sum(r["gain"] for r in part) == change["rise"]
            assert sum(r["loss"] for r in part) == change["fall"]
