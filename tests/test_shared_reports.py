from pathlib import Path

from plot_contour_audit import read
from plot_shared_targets import figure


def test_shared_figure():
    assert Path("paper/shared_targets.svg").read_text(encoding="utf8") == figure()


def test_first_failure_and_control_deltas():
    s = {(r["method"], r["group"]): r for r in read("shared_seams")}
    for v in s.values():
        assert int(v["raw"]) + int(v["repair"]) - int(v["harm"]) == int(v["fixed"])
        assert int(v["fixed"]) - int(v["remap_given_fixed"]) == int(v["stable_length"])
        assert sum(
            int(v[k])
            for k in ("missing", "remap", "length", "role", "amount", "own", "pass")
        ) == int(v["n"])
    for v in read("shared_contrasts"):
        if v["subset"] == "all":
            metric = "stable_length" if v["metric"] == "physical" else "pass"
            assert int(v["delta"]) == int(s["E", "all"][metric]) - int(
                s[v["control"], "all"][metric]
            )
