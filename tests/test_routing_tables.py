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
