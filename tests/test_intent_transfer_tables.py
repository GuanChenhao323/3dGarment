import csv
from pathlib import Path


def read(name):
    path = Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    with path.open(encoding="ascii", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


SIZES = {"all": 500, "prior": 388, "unseen": 111, "new_order": 62, "new_graph": 34}


def check_totals(tag, archive):
    rows = {(r["support"], r["method"]): r for r in read(tag + "_scores")}
    original = {(r["support"], r["method"]): r for r in read(archive + "_scores")}
    for (s, k), r in rows.items():
        assert r["n"] == SIZES[s]
        a = original[s, k]
        assert all(r[f] == a[f] for f in r.keys() & a.keys())
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= r["verified_rule"]
            <= r["full_rule"]
            <= r["full_side"]
            <= r["full_kind"]
            <= r["complete"]
        )
        assert r["joint"] <= r["self_pass"]
        assert (
            sum(
                r[f]
                for f in ("bad_kind", "bad_side", "bad_amount", "bad_self", "joint")
            )
            == r["verified"]
        )
        assert (
            r["other_hits"]
            <= r["gather_hits"]
            <= r["hits"]
            <= r["matched"]
            <= r["seams"]
        )
    pairs = read(tag + "_pairs")
    for p in pairs:
        a, b = [rows[p["support"], p[k]] for k in ("method", "control")]
        n = p["n"]
        assert n == p["higher"] + p["lower"] + p["same"] == a["n"] == b["n"]
        k = p["metric"]
        diff = a[k] - b[k]
        assert round(diff * 1e6 / n) == p["delta_ppm"]
        if k not in ("other_hits", "gather_hits", "fixed_hits", "fixed_other"):
            assert diff == p["higher"] - p["lower"]
    return rows


def test_transfer():
    for name, old, count in (
        ("links", "conditional_garments", 2),
        ("degrees", "degree_garments", 3),
    ):
        tag = "intent_" + name
        scores = check_totals(tag, old)
        assert len(scores) == 15 and len(read(tag + "_pairs")) == count * 5 * 9
        rows = read(tag + "_transitions")
        assert len(rows) == count * 5 * 4
        for s, a, b in {(r["support"], r["method"], r["control"]) for r in rows}:
            part = {
                r["metric"]: r
                for r in rows
                if (r["support"], r["method"], r["control"]) == (s, a, b)
            }
            assert len(part) == 4 and sum(v["n"] for v in part.values()) == SIZES[s]
            for k, direction in ((a, "gain"), (b, "loss")):
                assert (
                    part[direction]["n"] + part["both"]["n"]
                    == scores[s, k]["incidence"]
                )
                for f in ("complete", "verified", "exact", "joint"):
                    assert (
                        sum(
                            v[f + "_" + direction] + v[f + "_both"]
                            for v in part.values()
                        )
                        == scores[s, k][f]
                    )
                    for v in part.values():
                        assert sum(v[f + "_" + col] for col in part) == v["n"]
