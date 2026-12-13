from verify_part_aux import SLOTS, owners, selected


def test_selections():
    path = {"actions": [1, 2]}
    src = {
        "plain": {"beam": [path], "picks": {"mean": 0}},
        "both": {"beam": [], "picks": {"mean": None}},
    }
    use, drafts = owners(selected(src, {"status": "ok", **path}))
    assert use == {"sum": "prefix", "mean": "mean", "prefix": "prefix"}
    assert drafts == {"prefix": [1, 2], "mean": None}
    assert SLOTS == {"prefix": "original", "sum": "plain", "mean": "both"}


def test_reuse():
    use, drafts = owners({"plain": [1], "both": [1], "original": None})
    assert use["mean"] == use["sum"] == "sum"
    assert len(drafts) == 2
