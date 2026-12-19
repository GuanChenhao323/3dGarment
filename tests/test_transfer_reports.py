from tests.test_plan_evidence_tables import read

STAGES = ("incomplete", "wrong", "self", "transfer", "cut", "check", "match", "joint")


def test_transfer_cascade():
    scores = {r["method"]: r for r in read("carc_scores")}
    stages = {r["method"]: r for r in read("relay_stages")}
    tails = {r["method"]: r for r in read("relay_causes")}
    assert len(scores) == 7 and scores.keys() == stages.keys() == tails.keys()
    for k, z in scores.items():
        s = stages[k]
        assert sum(s[m] for m in STAGES) == z["n"]
        assert s["incomplete"] + z["complete"] == z["n"]
        assert s["wrong"] + z["full_rule"] == z["complete"]
        assert s["joint"] == z["joint"] and s["cut"] <= z["t1_fail"]
        r = tails[k]
        assert r["near"] <= r["gap"] == r["ease"] + r["gather"]
        assert s["transfer"] <= r["gap"]
    pairs = {(r["method"], r["control"], r["metric"]): r for r in read("carc_pairs")}
    events = read("relay_events")
    assert len(events) == 12
    for z in events:
        k, e = z["method"], z["event"]
        metric, change = {
            "new_full": ("full_rule", "gain"),
            "lost_joint": ("joint", "loss"),
            "lost_verified": ("verified", "loss"),
        }[e]
        assert (
            z["n"]
            == sum(z[m] for m in STAGES)
            == pairs[k, k.split("_")[0], metric][change]
        )
        assert z["changed"] + z["same"] <= sum(
            z[f] for f in ("role", "amount", "own", "gap")
        )
        if e == "new_full":
            assert not z["wrong_any"]
        else:
            assert not z["joint"]
