"""Verify masked intervention counts against the frozen command reader."""

from tests.test_boundary_beam_reports import read


def test_intervention_reports():
    data = {(r["subset"], r["plan"]): r for r in read("receiver_intervention")}
    prior = {
        (r["subset"], r["plan"]): r
        for r in read("partial_vote")
        if r["method"] == "original"
    }
    assert len(data) == len(prior) == 6
    for key, r in data.items():
        assert r["n"] == prior[key]["n"]
        assert r["original"] == prior[key]["amount"]
        assert r["both"] == prior[key]["direction"]
        for m in ("original", "frequency", "receiver", "rotated", "gather", "ease"):
            assert 0 <= int(r[m]) <= int(r["both"])
    pairs = read("receiver_intervention_pairs")
    assert (
        len(pairs)
        == len({(r["subset"], r["plan"], r["method"], r["control"]) for r in pairs})
        == 54
    )
    for r in pairs:
        row = data[r["subset"], r["plan"]]
        assert int(r["gain"]) - int(r["loss"]) == int(row[r["method"]]) - int(
            row[r["control"]]
        )
    a, b = [
        {k: int(v) for k, v in data["all", p].items() if k not in ("subset", "plan")}
        for p in ("old_old", "pair_pair")
    ]
    go = (
        a["receiver"] >= max(a["original"] + 5, a["frequency"] + 1, a["rotated"] + 1)
        and b["receiver"] >= b["original"]
    )
    priority = "none"
    for m, c in (("gather", "ease"), ("ease", "gather")):
        if a[m] - a[c] >= 5 and b[m] > b[c]:
            priority = m
    assert read("receiver_intervention_gate") == [
        {"advance": str(int(go)), "priority": priority}
    ]
