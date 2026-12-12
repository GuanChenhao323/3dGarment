from grade_reachable_vertex import ALL, FIELDS, RAW, summarize


def test_common_failures():
    rows = []
    for i in range(2):
        r = {"rank": i + 1, "unseen": 0}
        for m in ALL:
            valid = int(i == 0 or m != "program")
            r[m] = {
                **dict.fromkeys(FIELDS, 0),
                "raw": dict.fromkeys(RAW, 0),
                "valid": valid,
                "generation_rejected": 1 - valid,
                "matched": 4 * valid,
                "fixed_raw": valid,
                "fixed_after": valid,
            }
        rows.append(r)
    summary, tests = summarize(rows)
    assert all(
        x["addresses"] == 4 and x["fixed_raw"] == x["common"] == 1 and x["n"] == 2
        for x in summary
    )
    assert all(t["n"] == (1 if t["metric"].startswith("fixed_") else 2) for t in tests)
