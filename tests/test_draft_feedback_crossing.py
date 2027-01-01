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
