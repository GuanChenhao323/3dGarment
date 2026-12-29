import numpy as np

from experiments.structure import corner_stats as stats


def test_paired_designs_and_units():
    rows = []
    for i in range(6):
        z = dict.fromkeys(stats.METRICS, 0)
        r = {"group": i // 2, "scores": {a: {"raw": z, "final": z} for a in stats.ARMS}}
        r["scores"]["coupled_image"]["final"] = dict(
            z, joint=i % 2, iou_ppm=250, cd_um=7
        )
        rows.append(r)
    out = stats.intervals("fixture", rows)
    for v in out:
        if v["arm"] == "coupled_image" and v["stage"] == "final":
            exp = {"joint": 500000, "iou_ppm": 250, "cd_um": 7}.get(v["metric"], 0)
            assert np.array_equal([v[k] for k in ("lo", "delta", "hi")], [exp] * 3)
            assert v["clusters"] == 3


def test_gate():
    b = {
        "n": 3,
        "verified": 2,
        "t2": 2,
        "t1_fail": 1,
        "valid": 3,
        "iou_ppm_sum": 2500000,
        "f1_ppm_sum": 2000000,
        "generation_rejected": 0,
        "solver_failed": 0,
        "relation_rejected": 0,
    }
    assert all(stats.gate(b, b, {"lo": 1}).values())
    for key, value in (
        ("t2", 1),
        ("verified", 1),
        ("t1_fail", 2),
        ("valid", 2),
        ("iou_ppm_sum", 2493999),
    ):
        assert not all(stats.gate({**b, key: value}, b, {"lo": 1}).values())
    assert not stats.gate(b, b, {"lo": 0})["joint"]
