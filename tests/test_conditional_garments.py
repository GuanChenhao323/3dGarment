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


def check_table(tag, columns, arms=4):
    scores = {(r["support"], r["method"]): r for r in read(tag + "_scores")}
    assert len(scores) == len(SIZES) * arms
    for (s, _), r in scores.items():
        n = r["n"]
        assert (
            n
            == SIZES[s]
            == sum(
                r[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
        )
        assert (
            0
            <= r["exact_verified"]
            <= r["verified"]
            <= r["strict"]
            <= min(r["t2"], r["complete"])
            <= r["valid"]
        )
        assert r["t2"] - r["strict"] <= r["valid"] - r["complete"]
        assert r["over"] <= r["matched"]
        assert r["final_bad"] <= r["requests"] and r["draft_bad"] <= r["requests"]
        assert max(r["iou_ppm"], r["f1_ppm"]) <= 1000000
    pairs = read(tag + "_pairs")
    assert len(pairs) == columns * len(SIZES)
    for p in pairs:
        a, b = [scores[p["support"], p[k]] for k in ("method", "control")]
        n = p["n"]
        assert n == p["higher"] + p["lower"] + p["same"] == a["n"] == b["n"]
        k = p["metric"]
        diff = a[k] - b[k]
        if k.endswith("_ppm"):
            assert abs(diff - p["delta_ppm"]) <= 1
        else:
            assert round(diff * 1000000 / n) == p["delta_ppm"]
            if k not in ("matched", "over", "pinned_over", "nonmodal_hit"):
                assert diff == p["higher"] - p["lower"]
        assert p["lo_ppm"] <= p["delta_ppm"] <= p["hi_ppm"]
    return scores


def test_unchanged_plain_control():
    scores = check_table("conditional_garments", 44)
    for row in read("simultaneous_scores"):
        if row["method"] == "two_separate" and row["support"] in SIZES:
            actual = scores[row["support"], "plain"]
            for k in actual.keys() - {"method"}:
                assert row[k] == actual[k]


def test_degree_garment_replay():
    scores = check_table("degree_garments", 33, 3)
    for row in read("conditional_garments_scores"):
        if row["method"] == "joint":
            assert scores[row["support"], "joint"] == row


def test_preserved_instruction_baseline():
    scores = check_table("conditional_controls", 26)
    prior = read("conditional_garments_scores")
    for r in prior:
        if r["method"] == "conditional":
            x = scores[r["support"], "separate"]
            assert all(x[k] == v for k, v in r.items() if k != "method")
            assert x["pinned_over"] == x["over"]
            for k in ("equal", "coupled", "measured"):
                other = scores[r["support"], k]
                assert (
                    other["pinned"] == x["matched"]
                    and other["nonmodal"] == x["nonmodal"]
                )
