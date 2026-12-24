import copy

from experiments.structure.grade_sewn_spacing import (
    ARMS,
    diagnostic_groups,
    gate,
    measure,
    medians,
)


def test_conditional_between_only():
    row = {"result": {"flags": {"between_only": 1}}, "groups": {"success": 0}}
    source = {"oriented": 1, "original": 0}
    assert diagnostic_groups(source, row)["between_only"] == 0
    row["groups"]["success"] = 1
    source["original"] = 1
    assert diagnostic_groups(source, row)["between_only"] == 1
    row["result"]["flags"]["between_only"] = 0
    assert diagnostic_groups(source, row)["between_only"] == 0


def test_gate():
    counts = {
        k: dict.fromkeys(
            ("signed_verified", "signed_joint", "t1_fail", "iou_ppm", "f1_ppm"), 20
        )
        for k in ARMS
    }
    counts["spacing"]["signed_joint"] += 1
    local = {k: {"between": 3, "median": 16.0} for k in ARMS}
    local["spacing"] = {"between": 2, "median": 15.0}
    assert gate(counts, local, 500)["advance"] == 1
    for k in ("signed_verified", "signed_joint", "iou_ppm", "f1_ppm", "t1_fail"):
        z = copy.deepcopy(counts)
        z["spacing"][k] += 1 if k == "t1_fail" else -600000
        assert not gate(z, local, 500)["advance"]
    local["chord"]["median"] = 15.0
    assert not gate(counts, local, 500)["advance"]


def test_paired_median():
    s = [{k: {"rms": i + int(k != "spacing")} for k in ARMS} for i in range(9)]
    z = medians(s, "sample")[0]
    assert z["lower"] == 9 and z["lo_um"] == z["hi_um"] == -1000


def test_failed_drawing():
    assert measure(None, None, None) == {"rms": None, "between": 1, "blocked": 1}
