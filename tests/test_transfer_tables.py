from tests.test_published_edit_readback import load


def test_edit_flow():
    data = load("edit_transfer_scores")
    old = {
        (r["metric"], r["method"]): r
        for r in load("edit_readback_scores")
        if r["support"] == "all"
    }
    assert len(data) == 10
    for r in data:
        p = old[r["metric"], r["method"]]
        assert all(r[k] == p[k] for k in ("hit", "full", "n", "selected"))
        assert (
            r["selected"] == r["solver_failed"] + r["changed"] + r["cut"] + r["tested"]
        )
        assert r["retained_full"] <= r["retained"] <= r["clean_hit"] <= r["hit"]
        assert r["retained_full"] <= r["full"]
        assert r["retained"] <= r["both_valid"] <= r["tested"]
        for name in ("dxf", "rest"):
            assert (
                r["retained"] <= r[name + "_pass"] <= r["tested"] - r[name + "_failed"]
            )
            failed_hit = (
                r["clean_hit"]
                - r[name + "_pass"]
                + r[name + "_gained"]
                - r[name + "_lost"]
            )
            assert 0 <= failed_hit <= r[name + "_failed"]
        base = next(
            z for z in data if z["metric"] == r["metric"] and z["method"] == "stored"
        )
        for f in ("retained", "retained_full"):
            assert r[f + "_stored_only"] - r[f + "_other_only"] == base[f] - r[f]
    stable = {r["method"]: r for r in data if r["metric"] == "stable"}
    assert sum(r["tested"] for r in stable.values()) == 551
    counts = load("edit_crossings")
    for r in counts:
        other = stable[r["method"]]
        assert r["tested"] == other["tested"]
        assert (
            r["mesh_failed"]
            == other["rest_failed"]
            == r["both_spacings"]
            == r["crossed"]
        )
        assert r["raw"] == r["roots"] == 2 * r["crossed"] and r["simplified"] == 0
        assert r["hit_crossed"] == r["full_crossed"] == 0
