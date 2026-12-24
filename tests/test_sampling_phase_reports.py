from paper.plot_closure_transfer import read


def test_sampling_phase_accounting():
    def index(name):
        return {
            (z["group"], int(z.get("quarter", 0))): {
                k: int(v) for k, v in z.items() if k not in ("group", "quarter")
            }
            for z in read(name)
        }

    phase = index("sampling_phase")
    both = index("sampling_stability")
    sizes = {"all": 177, "negligible": 19, "other": 39, "miss": 1, "complete": 118}
    assert len(phase) == 20 and len(both) == 5
    for group, n in sizes.items():
        b = both[group, 0]
        assert b["n"] == n and b["any_link"] <= b["any_change"] <= n
        assert b["both_outcomes"] <= b["any_change"]
        if group not in ("negligible", "all"):
            assert b["any_link"] == 0
        first = phase[group, 0]
        assert first["changed"] == first["slots"] == 0
        assert (
            first["compatible"]
            == {"all": 119, "negligible": 0, "other": 0, "miss": 1, "complete": 118}[
                group
            ]
        )
        for q in range(4):
            t = phase[group, q]
            assert t["n"] == n
            assert t["compatible"] == first["compatible"] + t["gain"] - t["loss"]
            assert t["touch"] <= t["changed"] <= b["any_change"]
            assert t["touch"] <= t["link_slots"] <= t["slots"]
            assert t["gain"] + t["loss"] <= min(t["changed"], b["both_outcomes"])
    for table, nq in ((phase, 4), (both, 1)):
        for q in range(nq):
            for k, v in table["all", q].items():
                assert v == sum(table[group, q][k] for group in sizes if group != "all")
