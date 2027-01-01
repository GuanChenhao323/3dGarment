from pathlib import Path

from paper.plot_draft_feedback import figure
from tests.test_draft_feedback_tables import read


def test_paths():
    scores = {
        (r["reader"], r["stage"], r["arm"]): r
        for r in read("scores")
        if r["group"] == "all"
    }
    paths = read("crossing")
    for t in ("graph", "proxy"):
        for s in ("raw", "final"):
            for metric in (
                "joint",
                "self_pass",
                "verified",
                "full_rule",
                "t2",
                "t1_fail",
            ):
                rows = [
                    r
                    for r in paths
                    if (r["reader"], r["stage"], r["metric"]) == (t, s, metric)
                ]
                assert sum(r["n"] for r in rows) == 500
                for i, k in enumerate(("hh", "hf", "fh", "ff"), 1):
                    assert scores[t, s, k][metric] == sum(
                        r["n"] for r in rows if r["path"][i] == "1"
                    )
    assert (Path(__file__).parents[1] / "paper/draft_feedback.svg").read_text(
        encoding="utf8"
    ) == figure()


def test_paper_feedback_rows():
    root = Path(__file__).parents[1]
    text = (root / "docs/draft-feedback-results.md").read_text(encoding="utf8")
    table = [
        line.split("|")[1:-1]
        for line in text.splitlines()
        if line.startswith("| ") and not line.startswith("| Reader")
    ]
    data = {
        (r["reader"], r["arm"]): r
        for r in read("scores")
        if r["group"] == "all" and r["stage"] == "final"
    }
    from tests.test_degree_forest_tables import records

    data["count", "aa"] = next(
        r
        for r in records("conditioned_count_scores")
        if (r["arm"], r["group"], r["stage"]) == ("aa", "all", "final")
    )
    order = (
        "graph hh",
        "graph hf",
        "graph fh",
        "graph ff",
        "proxy hf",
        "proxy fh",
        "proxy ff",
        "count aa",
        "graph mode",
        "graph equal",
    )
    for key, row in zip(order, table, strict=True):
        r = data[tuple(key.split())]
        assert [int(x) for x in row[1:8]] == [
            r[m]
            for m in (
                "complete",
                "full_rule",
                "self_pass",
                "t2",
                "verified",
                "joint",
                "t1_fail",
            )
        ]
        assert [x.strip() for x in row[8:]] == [
            f".{r[k]:06d}" for k in ("iou_ppm", "f1_ppm")
        ]
