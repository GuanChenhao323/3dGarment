"""Check all changes of the pre/post projection endpoints from public reports."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def screen_data():
    data = {(v["group"], v["mm"], v["arm"]): v for v in read("projected_screen_counts")}
    assert len(data) == 60
    return data


def test_changes():
    source = {
        (v["group"], v["mm"], v["arm"]): v
        for v in read("localized_closure_counts")
        if v["test"] == "over"
    }
    for (group, h, arm), r in screen_data().items():
        start = source[group, h, ("free" if arm.startswith("late") else arm)]
        assert start["joint_screen"] == r["before"]
        assert start["n"] == r["n"] and start["eligible"] == r["eligible"]
        left, right, fixed, lost = [
            int(r[k]) for k in ("before", "after", "fixed", "lost")
        ]
        assert right - left == fixed - lost
        assert 0 <= lost <= left and 0 <= fixed <= right
        assert right + lost <= int(r["eligible"])
        for k in ("length_ok", "cut_ok", "located"):
            assert right <= int(r[k]) <= int(r["eligible_solved"]) <= int(r["eligible"])


def test_paired_and_decision():
    data = screen_data()
    pairs = read("projected_screen_pairs")
    assert len(pairs) == 60
    for r in pairs:
        a, b = (data[r["group"], r["metric"], r[k]] for k in ("arm", "control"))
        diff = int(a["after"]) - int(b["after"])
        assert diff == int(r["gain"]) - int(r["loss"])
        assert int(r["delta_ppm"]) == round(1e6 * diff / int(a["n"]))
    z = {
        k: int(v["after"]) for (g, h, k), v in data.items() if g == "all" and h == "20"
    }
    gate = read("projected_screen_gate")[0]
    assert int(gate["net"]) == z["predicted"] - z["equal"]
    assert int(gate["survives"]) == int(
        int(gate["net"]) >= 11 and z["predicted"] > z["shift"]
    )
    assert int(gate["early_net"]) == z["predicted"] - z["late"]
    assert int(gate["late_net"]) == z["late"] - z["late_equal"]


def test_movement():
    rows = read("projected_screen_motion")
    assert len(rows) == 15
    for v in rows:
        assert 0 <= int(v["total_over10"]) <= int(v["valid"]) <= int(v["n"])
        if int(v["valid"]):
            assert 0 <= int(v["local_um"]) <= 10000
        if v["arm"].startswith("late"):
            assert v["local_um"] == v["total_um"] and v["total_over10"] == "0"
