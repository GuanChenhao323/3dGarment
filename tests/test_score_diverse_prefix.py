from score_diverse_prefix import METRICS, compare
from score_prefix_beam import DIVERSITY, METHODS


def test_union_counts_designs_once_with_other_search():
    rows = []
    for i in range(1, 4):
        v = dict.fromkeys(METRICS, int(i <= 2))
        original = dict.fromkeys(METRICS, int(i >= 2))
        rows.append(
            {
                "rank": i,
                "group": "seen",
                "novel": 0,
                "unseen": 0,
                **dict.fromkeys(DIVERSITY, 1),
                **{m: v for m in METHODS},
                "old": {m: original for m in METHODS},
            }
        )
    table = compare(rows)
    a = next(r for r in table["summary.csv"] if r["method"] == "any")
    assert (a["exact"], a["pooled_exact"]) == (2, 3)
    b = next(r for r in table["pairs.csv"] if r["metric"] == "exact")
    assert b["higher"] == b["lower"] == 1
