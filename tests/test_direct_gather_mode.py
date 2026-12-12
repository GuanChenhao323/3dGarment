from direct_gather_mode import FIELDS, POLICIES, family, summarize
from solve_modal_gather import fixed


def test_mode_over_reference_gathers():
    op = ["gather", None, None, 1.1]
    assert family([["ease"]]) == "ordinary"
    assert family([op, op, ["seam_equal"]]) == "modal"
    assert family([op, ["gather", None, None, 1.13]]) == "other"
    assert fixed([0, ["ease", 1, 0.1], ["gather", 0, 1.27]], 1.1) == [
        0,
        0,
        ["gather", 0, 1.1],
    ]


def test_modal_change_counts_keep_unmatched_designs():
    row = {"rank": 1, "unseen": 0, "family": "ordinary"}
    for m in POLICIES:
        row[m] = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
    tables = summarize([row])
    assert len(tables["summary.csv"]) == 10
    assert all(r["n"] == int(r["subset"] == "ordinary") for r in tables["changes.csv"])
