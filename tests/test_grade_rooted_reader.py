from grade_rooted_reader import gate


def test_screen_requires_both_role_gains():
    rows = [
        {
            "cohort": "all",
            "kind_group": "all",
            "arm": arm,
            "mode": m,
            "side": 2 if m == "root" else 1,
            "three": 0,
            "full_rule": 0,
        }
        for arm in ("geometry", "program")
        for m in ("root", "named", "words")
    ]
    assert not gate(rows)
    rows[0]["full_rule"] = 1
    assert gate(rows)
    rows[-1]["side"] = 2
    assert not gate(rows)
