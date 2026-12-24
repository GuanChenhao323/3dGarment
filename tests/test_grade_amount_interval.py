from experiments.structure.grade_amount_interval import ARMS, decision


def test_decision_does_not_confuse_parity_and_advantage():
    s = dict.fromkeys(ARMS, 2)
    n = dict.fromkeys(ARMS, 144)
    t = {"all": n, "separated": s}
    s.update(tolerance6=5, tolerance4=5)
    assert decision(t)["execute"] == 1 and not decision(t)["image_edge"]
    s["tolerance4"] = 4
    assert decision(t)["image_edge"]
    for m in ("original", "uniform", "mean4", "mean6"):
        s[m] = 5
        assert not decision(t)["execute"]
        s[m] = 2
    n["tolerance6"] = 143
    assert not decision(t)["execute"] and not decision(t)["image_edge"]
