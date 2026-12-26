import csv
from pathlib import Path


def rows(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def test_counts():
    all_cells = rows("height_count_cross")
    assert len(all_cells) == 27
    for k, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        cells = [r for r in all_cells if r["group"] == k]
        assert len({(r["panels"], r["stitches"]) for r in cells}) == 9
        assert sum(int(r["n"]) for r in cells) == n
        assert not sum(int(r["failed"]) for r in cells)
        for r in cells:
            for col in ("panels", "stitches"):
                x = int(r[col + "_absolute"])
                assert x == 0 if r[col] == "same" else x >= int(r["n"])
    assert sum(int(r["n"]) for r in cells if r["stitches"] != "same") == 34


def test_upper_bounds():
    data = rows("height_vocabulary_limit")
    assert len(data) == 15
    for k, n in (("miss", 34), ("hit", 8), ("total", 42)):
        d = {r["policy"]: r for r in data if r["stitches"] == k}
        assert len(d) == 5
        for r in d.values():
            assert n == int(r["n"]) == int(r["upper"]) + int(r["impossible"])
            assert int(r["upper"]) == int(r["feasible"]) + int(r["unresolved"])
        for a, b in (
            ("image", "any"),
            ("mode", "any"),
            ("image", "image_roles"),
            ("any", "any_roles"),
            ("image_roles", "any_roles"),
        ):
            assert int(d[a]["feasible"]) <= int(d[b]["upper"])
    for policy in d:
        for metric in ("n", "feasible", "impossible", "unresolved", "upper"):
            assert int(d[policy][metric]) == sum(
                int(r[metric])
                for r in data
                if r["policy"] == policy and r["stitches"] != "total"
            )
    assert int(d["any"]["upper"]) >= 3 and int(d["any_roles"]["upper"]) >= 39
