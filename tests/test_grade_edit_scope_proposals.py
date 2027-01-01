from experiments.structure.grade_edit_scope_proposals import offers, summarize


def test_distinct_scopes_can_explain_repeated_changes():
    a = (("p", 0), ("q", 1))
    b = (("q", 2), ("r", 4))
    raw = {
        "choices": {k: [[b], [a]] for k in ("panel", "pairs", "hard", "soft", "prior")},
        "dictionary": [[a], [b]],
        "hard_dictionary": [[a], [b]],
    }
    avail = {a, b}
    options = offers(raw, avail, avail)
    edits = [("ratio", {a}), ("physical", {a}), ("physical", {a}), ("physical", {a, b})]
    r, _ = summarize("physical", "unseen", [(True, options, edits, avail, avail)], True)
    s = {i["budget"]: i for i in r if i["method"] == "pairs"}
    assert s[3]["edits"] == s[3]["eligible"] == 3
    assert s[3]["observed"] == 1 and s[3]["hit"] == 2
    assert s[1]["hit"] == 0 and s[1]["shown"] == 1


def test_donor_exchange_blocks_exact_match():
    a = (("p", 0), ("q", 1))
    choices = {
        k: [frozenset([a[::-1]])]
        for k in (
            "panel",
            "hard",
            "soft",
            "pairs",
            "prior",
            "dictionary",
            "hard_dictionary",
        )
    }
    r, _ = summarize(
        "physical",
        "unseen",
        [(False, choices, [("physical", {a})], {a}, {a[::-1]})],
        True,
    )
    assert all(v["eligible"] == 1 and v["variables"] == v["hit"] == 0 for v in r)
