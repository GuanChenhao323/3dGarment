import pytest
from grade_cycle_messages import FIELDS, check_command, gate
from plot_contour_audit import ROOT, read
from plot_panel_inventory import figure


def test_aligned_counts():
    ref = {(r["subset"], r["method"]): r for r in read("inventory_plans")}
    out = read("cycle_scores")
    assert len(out) == 45
    for r in out:
        old = ref[r["subset"], r["source"]]
        assert r["n"] == old["n"]
        assert r["oriented"] == old["oriented"]
        v = [int(r[f]) for f in FIELDS]
        assert v == sorted(v, reverse=True)
        if r["method"] == "original":
            assert all(r[f] == old[f] for f in FIELDS)
    idx = {
        (r["subset"], r["source"], r["method"]): {k: int(r[k]) for k in FIELDS}
        for r in out
    }
    assert len(idx) == 45
    assert gate(idx) == {k: int(v) for k, v in read("cycle_gate")[0].items()}
    effects = read("cycle_effects")
    assert len(effects) == 108
    for r in effects:
        s, t, k = r["subset"], r["source"], r["metric"]
        assert (
            idx[s, t, "graph"][k] - idx[s, t, r["control"]][k]
            == int(r["delta"])
            == int(r["gain"]) - int(r["loss"])
        )
    assert (ROOT / "paper/panel_inventory.svg").read_text(encoding="utf8") == figure()


@pytest.mark.parametrize(
    "cmd", [[], [["gather", 0, float("nan")]], [["ease", 2, 0.1]], [["equal", 0, 0]]]
)
def test_invalid_command(cmd):
    with pytest.raises(ValueError):
        check_command(cmd, 1)


def test_inventory_coverage():
    for r in read("inventory_capacity"):
        assert (
            0
            <= int(r["identical"])
            <= int(r["one"])
            <= int(r["two"])
            <= int(r["complete"])
            <= int(r["n"])
        )
    for r in read("inventory_roles"):
        assert int(r["feasible"]) == int(r["donor"]) + int(r["attainable_miss"])
        assert int(r["attainable_miss"]) == sum(
            int(r[k]) for k in ("all_legal", "some_legal", "none_legal")
        )
