import csv
from pathlib import Path

from grade_bundle_consensus import gate


def rows(name):
    path = Path("reports") / f"consensus_{name}.csv"
    with path.open(newline="") as f:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def test_screen_agrees_with_partition():
    scores = {r["arm"]: r for r in rows("screen")}
    assert len(scores) == 7
    assert gate(scores) == {
        k: v for k, v in rows("gate")[0].items() if k != "different_sites"
    }
    for s in scores.values():
        assert s["images"] == 500 and s["matched"] == 10138
        assert s["excluded"] == scores["separate"]["excluded"] + s["new"] - s["removed"]
    audit = rows("audit")

    def count(k, **cond):
        return sum(r[k] for r in audit if all(r[f] == v for f, v in cond.items()))

    assert count("matched") == scores["program"]["matched"]
    assert count("matched", group="unavailable") + rows("support")[0][
        "matched"
    ] == count("matched")
    assert count("excluded") == scores["separate"]["excluded"]
    for k in ("new", "removed"):
        assert count(k) == scores["program"][k]
    rules = {r["arm"]: r for r in rows("rules")}
    for k, field in [("program", "after"), ("separate", "before")]:
        assert count(field, kind="gather") == rules[k]["three"]
        assert (
            count(field)
            == count("matched")
            - rules[k]["actual"]
            - rules[k]["spurious"]
            + rules[k]["three"]
        )
    program = next(r for r in rows("change") if r["arm"] == "program")
    assert count("matched", changed=1) == program["changed"] - sum(
        v for k, v in program.items() if k.endswith("_unknown")
    )
    assert (
        count("excluded", group="unavailable"),
        count("excluded", group="none_correct"),
        count("excluded", group="corrected"),
    ) == (263, 105, 13)
    assert (count("third_only"), count("third_used")) == (42, 2)
