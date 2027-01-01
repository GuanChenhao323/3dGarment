from tests.test_degree_forest_tables import records


def test_menu_recovers_frozen_readers_and_bounds_them():
    baseline = records("transition_instruction_counts")
    rows = records("transition_vocabulary")
    t = {(r["group"], r["pool"], r["resolution"], r["reader"]): r for r in rows}
    assert len(rows) == len(t) == len(baseline) == 72
    for b in baseline:
        g, p, m, k = (b[x] for x in ("group", "pool", "resolution", "reader"))
        v = t[g, p, m, "menu"]
        assert (
            v["n"] == b["n"]
            and v["graph"] == b["graph"]
            and v["structure"] == b["structure"]
        )
        assert v["graph"] >= v["structure"] >= v["kind"] >= v["side"] >= v["full"]
        if k == "equal":
            continue
        assert b == t[g, p, m, k]
        for j in ("structure", "kind", "side", "full"):
            assert v[j] >= b[j]
            assert t[g, p, "sewn", "menu"][j] >= t[g, p, "exact", "menu"][j]
            assert (
                t[g, "whole", m, "menu"][j]
                >= t[g, "height", m, "menu"][j] + t[g, "gains", m, "menu"][j]
            )
