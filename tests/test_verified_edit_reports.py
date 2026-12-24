"""Cross-check every retained trial, method and denominator in public tables."""

import csv
from pathlib import Path


def read(stem):
    with Path("reports", stem + ".csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def test_program_failures():
    c = read("verified_edit_errors")
    for r in read("verified_edit_parents"):
        arm = r["arm"]
        cells = [x for x in c if x["arm"] == arm]
        assert int(r["inputs"]) == 500
        assert int(r["verified"]) == sum(
            int(r[k]) for k in ("joint", "both_fail", "rule_only_fail", "own_only_fail")
        )
        assert all(
            x["self_fail"] == "0"
            and (x["error"] == "correct" or "ease" in (x["pred"], x["truth"]))
            for x in cells
        )
        assert (
            sum(int(x["stitches"]) for x in cells if x["error"] != "correct")
            == {"keep": 92, "soft": 5}[arm]
        )


def test_all_response_counts():
    first, last = [
        {(x["arm"], x["subset"], x["reader"]): x for x in read(s)}
        for s in ("verified_edit_responses", "arc_pin_responses")
    ]
    ledger = read("verified_edit_inputs")
    assert sum(int(x["images"]) for x in ledger) == 500
    for data in (first, last):
        for (arm, group, k), r in data.items():
            baseline = data[arm, group, "attached"]
            assert int(r["success"]) - int(baseline["success"]) == int(
                r["gains"]
            ) - int(r["losses"])
            assert (
                int(r["success"])
                <= int(r["target"])
                <= int(r["edits"]) - int(r["blocked"])
            )
            if group == "all":
                meta = next(x for x in ledger if x["arm"] == arm)
                assert r["edits"] == meta["requests"]
                for field in ("success", "edits", "harm", "target", "cut", "blocked"):
                    assert int(r[field]) == sum(
                        int(data[arm, m, k][field]) for m in ("correct", "wrong")
                    )
    for (arm, group, k), r in first.items():
        if group != "all":
            continue
        retry = last[arm, "retry", k]
        after = last[arm, group, k]
        assert (
            int(r["blocked"])
            == int(retry["edits"])
            == sum(int(x["blocks"]) for x in read("arc_pin_inputs") if x["arm"] == arm)
        )
        for field in (
            "success",
            "harm",
            "cut",
            "gains",
            "losses",
            "target",
            "limited",
            "broken",
        ):
            assert int(after[field]) == int(r[field]) + int(retry[field])
