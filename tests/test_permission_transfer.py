from summarize_permission_assembly import summary
from transfer_permissions import inspect_lengths


def test_asymmetric_transfer_records_instruction_and_reference_separately():
    a = ("a", 3)
    b = ("b", 2)
    truth = [["ease", a, b, 0.05]]
    plain = [["seam_equal", a, b]]
    z = inspect_lengths({a: 105, b: 100}, truth, plain, [], 0)
    assert z["ok"] and z["own_over"] == [0] and not z["over"]
    assert not inspect_lengths({a: 105, b: 100}, truth, plain, ["invalid"], 0)["ok"]


def test_early_stop_and_inherited_intersections_are_distinct():
    base = dict.fromkeys(
        (
            "failed",
            "converged",
            "nonlocal_start",
            "nonlocal_final",
            "initial_inside",
            "min_body_um",
            "gap_start_um",
            "gap_final_um",
            "gap_max_um",
            "strain_p95_ppm",
        ),
        0,
    )
    rows = [
        dict(base, sample=i, method=k, frames=240)
        for i in range(4)
        for k in ("parent", "a", "b", "c", "d")
    ]
    rows[0]["nonlocal_final"] = 5
    rows[1]["nonlocal_final"] = 6
    rows[2]["failed"] = 1
    rows[3]["frames"] = 80
    rows[6]["nonlocal_final"] = 5
    parents, edits = summary(rows)
    assert parents["end_hits"] == 1
    assert edits["n"] == 16 and edits["full"] == 14 and edits["failed"] == 1
    assert edits["end_hits"] == 2 and edits["new_end_hits"] == 1
