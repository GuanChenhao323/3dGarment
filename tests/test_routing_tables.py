"""Compare the registered trajectory counts to the independent original tables."""

import csv
from pathlib import Path


def table(name):
    with (
        Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    ).open() as file:
        return list(csv.DictReader(file))


def test_control_replay():
    old = {(r["subset"], r["method"]): r for r in table("gain_contacts")}
    assert len(old) == 12
    rows = table("leg_reference") + table("leg_generated")
    assert (
        len(rows)
        == len({(r["subset"], r["method"], r["arm"], r["frame"]) for r in rows})
        == 144
    )
    assert {(r["subset"], r["method"]) for r in rows} == set(old)
    for r in rows:
        if r["arm"] != "control":
            continue
        before = old[r["subset"], r["method"]]
        suffix = "start" if r["frame"] == "-1" else "f" + r["frame"]
        if suffix != "f10":
            assert r["remote"] == before[suffix + "_remote"]
        if suffix == "f239":
            assert [r[k] for k in ("inside", "static", "gap_um")] == [
                before[k] for k in ("inside", "converged", "seam_max_um")
            ]


def test_registered_counts():
    for name, expected, attempts in [
        ("leg_reference", (6, 4, 0), 3),
        ("leg_generated", (12, 6, 0), 9),
    ]:
        data = table(name)
        for f, n in zip((40, 60, 239), expected, strict=True):
            rows = [r for r in data if int(r["frame"]) == f]
            assert len(rows) == 2 * attempts
            assert sum(int(r["closed"] or 0) for r in rows if r["arm"] == "guide") == n
            assert all(r["closed"] == "0" for r in rows if r["arm"] == "control")
            for r in rows:
                if r.get("rejected") == "1":
                    assert (
                        r["subset"] == "layout_2"
                        and r["arm"] == "guide"
                        and not any(
                            r[k]
                            for k in ("wrapped", "closed", "gap_um", "top_mm", "clean")
                        )
                    )
                elif f == 239 and r["arm"] == "guide":
                    assert (
                        int(r["top_mm"]) < 0
                        and int(r["gap_um"]) < 3000
                        and r["clean"] == "0"
                    )
        assert sum(int(r.get("rejected", 0)) for r in rows) == (
            3 if attempts == 9 else 0
        )


def test_clearance_and_support():
    import math

    bounds = table("waist_bounds")
    assert len(bounds) == 2
    for r in bounds:
        cap = 250 * math.pi + 240
        assert round(1000 * cap) == int(r["capsule_um"])
        assert math.floor(
            1e6 * ((cap - 3 * int(r["bridges"])) * 1000 / int(r["rest_um"]) - 1)
        ) == int(r["extension_lower_ppm"])
    trials = {
        (r["subset"], r["body"], r["fixture"], r["frame"]): r
        for r in table("waist_support")
    }
    assert len(trials) == 24
    assert [k for k, v in trials.items() if v["clean"] == "1"] == [
        ("layout_2", "mean", "1", "239")
    ]
    residue = table("waist_residuals")
    assert len(residue) == 12
    for r in residue:
        c = trials[r["subset"], r["body"], "1", r["frame"]]
        assert c["remote"] == r["remote"] and c["gap_um"] == r["gap_um"]
    for r in table("hem_transfer"):
        if r["method"] == "reference":
            old = trials["layout_2", "mean", "1", r["frame"]]
            assert all(r[k] == old[k] for k in r.keys() & old.keys())


def test_all_variants_replayed():
    transfer = table("hem_transfer")
    old = {r["method"]: r for r in transfer if r["frame"] == "239"}
    assert len(transfer) == 12 and len(old) == 4
    assert [int(r["contact"]) for r in transfer if r["method"] == "reference"] == [
        28,
        12,
        0,
    ]
    variants = table("shared_waist")
    assert len(variants) == len({(r["method"], r["arm"]) for r in variants}) == 8
    for r in variants:
        original = old[r["method"]]
        assert r["closed"] == "2" and r["inside"] == "0"
        if r["arm"] == "individual" or r["method"] == "reference":
            assert all(r[k] == original[k] for k in r.keys() & original.keys())
        if r["method"] == "reference":
            assert r["strong"] == "1" and r["shift_um"] == "0"
        else:
            assert r["strong"] == "0" and int(r["contact"]) > 0 and int(r["remote"]) > 0
            assert (
                r["bad_on_waist"]
                == r["bad_pairs"]
                == ("5" if r["arm"] == "individual" else "0")
            )
            assert (int(r["gap_um"]) <= 3000) == (r["arm"] == "shared")
