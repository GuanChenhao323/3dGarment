from experiments.structure import grade_port_acceptance as g


def test_unchanged_program_uses_its_own_commands():
    r = {
        "raw_" + k: 0
        for k in (*g.METRICS, "peak_um", "solver_failed", "generation_rejected")
    }
    r.update(raw_attached=1, raw_verified=1)
    assert g.one(r, "program", False)["joint"] == 1
    assert g.one(r, "equal", False)["joint"] == 0


def test_fidelity_budget_and_net_retention():
    raw = {"iou_ppm": 600000000, "f1_ppm": 700000000, "n": 500, "t2": 10}
    always = {**raw, "t2": 110, "joint": 50}
    r = {**always, "t2": 100, "f1_ppm": 699000000, "policy": "complete"}
    assert g.decision(raw, always, r)["passed"]
    for k in ("f1_ppm", "t2", "joint"):
        assert not g.decision(raw, always, {**r, k: r[k] - 1})["passed"]
