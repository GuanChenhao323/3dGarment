"""Cross-check S81 to S83 paired scores, local support and first relaxations."""

from tests.test_boundary_beam_reports import read


def cells(name):
    rows = read(name)
    d = {(r["subset"], r["method"]): r for r in rows}
    assert len(rows) == len(d)
    return d


def test_unchanged_old_and_complete_paired_scores():
    baseline = cells("boundary_beam")
    for name, count in (("cyclic_evidence", 5), ("ring_credit", 4)):
        data = cells(name)
        assert len(data) == 3 * count
        for (tag, m), r in data.items():
            old = baseline[tag, "balanced"]
            assert r["budget"] == old["budget"] and r["n"] == old["n"]
            if m == "old":
                assert {**r, "method": "balanced"} == old
            assert (
                int(r["first_exact"])
                <= int(r["four_exact"])
                <= int(r["support"])
                <= int(r["n"])
            )
            for p in ("first_", "four_"):
                assert (
                    int(r[p + "amount"])
                    <= int(r[p + "direction"])
                    <= int(r[p + "exact"])
                    <= int(r[p + "graph"])
                )
        pairs = read(name + "_pairs")
        keys = {(d["subset"], d["method"], d["control"], d["metric"]) for d in pairs}
        assert len(keys) == len(pairs) == 3 * count * (count - 1) // 2 * 9
        for d in pairs:
            x, y = [data[d["subset"], d[k]] for k in ("method", "control")]
            k = d["metric"]
            assert int(x[k]) - int(y[k]) == int(d["gain"]) - int(d["loss"])
    for d in read("cyclic_evidence_gaps"):
        s = baseline[d["subset"], "balanced"]
        assert int(d["n"]) == int(s["support"]) - int(s["first_exact"])
        assert sum(int(d[k]) for k in ("won", "lost", "tied")) == int(d["changed"])
        assert int(d["old_help"]) + int(d["old_hurt"]) <= int(d["n"])


def test_unlimited_support_is_not_a_prediction():
    upper = cells("ring_credit_upper")
    actual = cells("ring_credit")
    ladder = cells("slot_ceiling")
    for key, r in upper.items():
        tag, m = key
        if m != "before":
            assert int(r["supported"]) >= int(actual[key]["support"])
        assert int(r["gain"]) - int(r["loss"]) == int(r["supported"]) - int(
            ladder[tag, "four"]["yes"]
        )
    for d in read("slot_ceiling_losses"):
        tag = d["subset"]
        stage = 0
        for k in ("budget", "four", "sixteen", "full"):
            stage += int(d[k])
            assert stage == int(ladder[tag, k]["yes"])
        assert stage + int(d["absent"]) == int(d["n"])
        assert int(ladder[tag, "budget"]["yes"]) == int(actual[tag, "old"]["support"])
        assert ladder[tag, "four"]["yes"] == upper[tag, "old"]["supported"]
