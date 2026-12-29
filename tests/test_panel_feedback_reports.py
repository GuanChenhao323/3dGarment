"""Check both conditions, all denominators and agreement with prior controls."""

from experiments.structure import feedback_stats as study
from tests.test_plan_evidence_tables import read


def test_controls():
    d = read("panel_feedback_scores")
    old = {(r["arm"], r["stage"]): r for r in read("novel_realization")}
    assert len(d) == 12
    for r in d:
        assert sum(r[k] for k in study.prior.COUNTS[:4]) == r["n"] == 42
        assert 0 <= r["joint"] <= r["verified"] <= r["complete"] <= r["valid"] <= 42
        assert r["peak_um"] <= (0 if r["stage"] == "raw" else 10000)
        if r["arm"] == "supplied":
            assert r["address"] == r["self_pass"]
            assert r["address_cut"] <= r["address"]
        else:
            assert r["address"] == r["address_cut"] == -1
        if r["model"] == "coupled":
            base = old[
                "autonomous" if r["arm"] == "autonomous" else "coupled_declared",
                r["stage"],
            ]
            for k in (
                *study.prior.COUNTS,
                *study.MEASURES,
                "joint",
                "full_rule",
                "directed",
                "peak_um",
            ):
                assert r[k] == base[k]
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                assert round(r[k + "_sum"] / 42) == base[k]


def test_paired():
    results = {
        (r["arm"], r["model"], r["stage"]): r for r in read("panel_feedback_scores")
    }
    paired = read("panel_feedback_changes")
    assert len(paired) == 60
    for z in paired:
        arm, stage, k = z["arm"], z["stage"], z["metric"]
        a = results[arm, z["model"], stage]
        b = results[arm, z["control"], stage]
        assert z["higher"] - z["lower"] == a[k] - b[k]
        assert z["higher"] + z["lower"] + z["same"] == 42
    gates = read("panel_feedback_gate")
    assert len(gates) == 3
    for z in gates:
        checks = []
        for arm in study.ARMS:
            for k, v in study.gate(results, z["model"], z["control"], arm).items():
                assert z[arm + "_" + k] == v
                checks.append(v)
        assert z["pass"] == int(all(checks))
