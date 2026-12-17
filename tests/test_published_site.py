"""Cross-check publicly released aggregates without access to private inputs."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def test_accounting_by_intervention():
    values = read("factor_scores")
    effects = read("factor_effects")
    for d in read("factor_counts"):
        g = d["support"]
        assert (
            int(d["reversed"])
            <= int(d["shared"])
            <= min(int(d["actual"]), int(d["predicted"]))
        )
        by = {v["arm"]: v for v in values if v["support"] == g}
        assert len(by) == 8
        for k in ("minimum", "fixed", "over", "cut", "unblocked"):
            changes = [
                int(x["reduction_x6"])
                for x in effects
                if x["metric"] == k and x["support"] == g
            ]
            assert len(changes) == 3
            assert sum(changes) == 6 * (int(by["predicted"][k]) - int(by["sda"][k]))


def test_screen_and_conflicts():
    table = {
        r.pop("arm"): {k: int(v) for k, v in r.items()} for r in read("site_screen")
    }
    ref = table["no_ease"]
    assert len(table) == 6
    for v in table.values():
        assert v["images"] == 500 and v["matched"] == 10138
        assert v["clear"] <= v["complete"] == 181
        assert v["excluded"] <= v["over"] <= v["matched"]
        assert ref["excluded"] - v["excluded"] == v["repaired"] - v["new"]
    for r in read("site_gate"):
        v = table[r["arm"]]
        assert int(r["advance"]) == int(
            v["excluded"] < min(ref["excluded"], table["separate"]["excluded"])
            and v["cut"] <= ref["cut"]
            and v["rejected"] <= ref["rejected"]
            and v["clear"] >= ref["clear"]
        )
    calls = {}
    for r in read("site_detection"):
        v = {k: int(q) for k, q in r.items() if k != "arm"}
        assert v["actual"] - v["missed"] == v["called"] - v["spurious"]
        calls[r["arm"]] = v["called"]
    assert calls["no_ease"] + calls["separate"] == calls["union"]
    assert calls["intersection"] == 0
