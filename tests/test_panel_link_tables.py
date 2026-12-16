import csv
from pathlib import Path


def read(tag):
    path = Path(__file__).resolve().parents[1] / "reports" / (tag + ".csv")
    with path.open(encoding="ascii", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_link_transitions():
    for tag, n, valid in (("links", 500, 485), ("supplied_links", 181, 181)):
        scores = {r["support"]: r for r in read(tag + "_scores")}
        assert scores["all"]["n"] == n and scores["all"]["valid"] == valid
        assert scores["complete"]["n"] == 181
        assert scores["unseen"]["n"] == (111 if n == 500 else 4)
        checks = read(tag + "_pairs")
        assert len(checks) == 27
        for r in checks:
            s = scores[r["support"]]
            assert s["n"] == r["n"] == r["higher"] + r["lower"] + r["same"]
            assert r["changed"] == s["changed"]
            assert s["changed"] + s["declined"] <= s["cut"] <= s["valid"]
            assert s["vertex_um"] <= s["bound_um"] <= 10000
            assert s["drift_nm"] <= 1 and s["fixed_tiny"] == 0
            assert r["after"] - r["before"] == r["delta"]
            if r["metric"] in (
                "verified",
                "exact_verified",
                "complete",
                "t1_fail",
                "t2",
            ):
                assert r["delta"] == r["higher"] - r["lower"]
            if r["metric"] == "t1_fail":
                assert r["before"] == s["changed"] and r["after"] == 0
            if r["metric"] == "verified":
                assert r["lower"] == 0 and r["before"] == 0
        if tag == "supplied_links":
            b = next(
                r
                for r in read("supplied_scores")
                if r["method"] == "both" and r["support"] == "complete"
            )
            assert b["t1_fail"] == scores["all"]["cut"]
