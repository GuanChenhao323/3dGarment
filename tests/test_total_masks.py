from audit_total_masks import profile

from tests.test_plan_evidence_tables import SIZES, read


def test_cyclic_rotation_and_subdivision():
    def ring(n, a, b):
        return profile(({"x": n}, [(("x", a), ("x", b), 0)]))

    assert ring(6, 0, 1) == ring(6, 5, 0)
    assert ring(6, 0, 1)["degrees"] == [2]
    assert ring(6, 0, 1)["positions"] != ring(6, 0, 2)["positions"]
    assert ring(6, 0, 1)["sizes"] != ring(7, 0, 1)["sizes"]


def test_corrected_versus_retained():
    scores = {(r["support"], r["method"]): r for r in read("stitch_total_scores")}
    m = {(r["support"], r["subset"]): r for r in read("stitch_total_masks")}
    assert len(m) == 2 * len(SIZES)
    for k in SIZES:
        a, b = m[k, "corrected"], m[k, "unchanged"]
        for r in (a, b):
            assert (
                r["exact"]
                <= r["positions"]
                <= r["sizes"]
                <= r["degrees"]
                <= r["panels"]
                <= r["n"]
            )
            assert r["exact"] <= r["oriented"] <= r["incidence"] <= r["degrees"]
        assert b["n"] == scores[k, "joint"]["stitches"]
        for j in ("n", "exact", "panels", "oriented", "incidence"):
            assert a[j] + b[j] == scores[k, "reference"][j]
        for j in ("exact", "oriented", "incidence"):
            assert b[j] == scores[k, "joint"][j]


def test_frozen_free_outcomes():
    rows = read("boundary_outcomes")
    assert len(rows) == 6
    base = next(
        r
        for r in read("bounded_centers_scores")
        if r["support"] == "all" and r["method"] == "free"
    )
    for k in rows[0]:
        if k != "stage":
            assert sum(r[k] for r in rows) == base[k]
    exact = next(r for r in rows if r["stage"] == "exact")
    assert exact["n"] == base["exact"]
    assert exact["verified"] == base["exact_verified"]
    assert exact["joint"] == base["exact_joint"]
