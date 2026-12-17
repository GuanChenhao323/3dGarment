import pytest
from repeated_coverage import ALL, ARMS, STAGES, summarize_one, tables


def sample():
    runs = {
        s: {
            "scores": {k: dict.fromkeys((*STAGES, "stitches"), 1) for k in ARMS},
            "rules": {
                "typed": {"mode": {"full_rule": 0}, "operations": {"full_rule": 0}}
            },
        }
        for s in ALL
    }
    return {"runs": runs, "novel": True, "unseen": True}


def test_reject_non_nested():
    r = sample()
    r["runs"][ALL[0]]["scores"]["typed"]["incidence"] = 0
    with pytest.raises(ValueError):
        summarize_one(r)


def test_counts_cannot_be_spliced():
    r = sample()
    for run in r["runs"].values():
        for k, v in run["scores"].items():
            v.update(dict.fromkeys(STAGES[2:], 0))
            v["panels" if k == "typed" else "stitches"] = 0
    result = summarize_one(r)
    assert result["coverage"]["union"]["panels"] == 6
    assert result["coverage"]["union"]["both"] == 0
    t = tables([result, summarize_one(sample())])["repeated_coverage.csv"]
    x = next(y for y in t if y["pool"] == "union" and y["metric"] == "both")
    assert x["first_failure"] == x["any"] == x["unanimous"] == 1
