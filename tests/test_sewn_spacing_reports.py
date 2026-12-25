"""Check the matched training comparison and the intrinsic distance diagnosis."""

import csv
from pathlib import Path


def read(suffix):
    with (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("sewn_spacing_" + suffix + ".csv")
    ).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def lookup(name):
    rows = read(name)
    out = {
        (v["group"], v["arm"]): {
            k: int(z) for k, z in v.items() if k not in ("group", "arm") and z != "none"
        }
        for v in rows
    }
    assert len(rows) == len(out) == 9
    return out


def test_scores_and_decision():
    scores = lookup("scores")
    loc = lookup("location")
    for (g, _), v in scores.items():
        assert v["n"] == {"all": 500, "unseen": 111, "novel": 42}[g]
        assert (
            v["signed_joint"]
            <= v["signed_verified"]
            <= v["verified"]
            <= v["complete"]
            <= v["n"]
        )
        assert v["signed_joint"] <= v["joint"] <= min(v["self_pass"], v["full_rule"])
    for (g, _), v in loc.items():
        assert v["n"] == {"matched": 301, "original": 87, "between_only": 17}[g]
        assert v["invalid"] <= v["between"] <= v["blocked"] <= v["n"]
    a, b, c = [scores["all", k] for k in ("spacing", "free", "chord")]
    assert (b["signed_verified"], b["signed_joint"], b["t2"], b["complete"]) == (
        111,
        87,
        181,
        184,
    )
    assert all(a[k] - b[k] != -1000 for k in ("iou_ppm", "f1_ppm"))
    s = ("signed_joint", "signed_verified")
    p, q, r = [loc["matched", k] for k in ("spacing", "free", "chord")]
    assert p["rms_um"] != min(q["rms_um"], r["rms_um"])
    checks = {
        "fidelity": all(a[k] >= b[k] - 1000 for k in ("iou_ppm", "f1_ppm")),
        "signed": all(a[k] >= max(b[k], c[k]) for k in s)
        and any(a[k] > b[k] for k in s),
        "cut": a["t1_fail"] <= b["t1_fail"],
        "location": all(p[k] < min(q[k], r[k]) for k in ("rms_um", "between")),
    }
    checks["advance"] = all(checks.values())
    assert read("gate") == [{k: str(int(v)) for k, v in checks.items()}]


def test_pairs():
    scores = {**lookup("scores"), **lookup("location")}
    pairs = read("pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs})
        == 90
    )
    for r in pairs:
        a, b = [scores[r["group"], r[f]] for f in ("arm", "control")]
        m = r["metric"]
        h, l = int(r["higher"]), int(r["lower"])
        assert h + l <= int(r["n"]) == a["n"] and int(r["lo"]) <= int(r["hi"])
        diff = a[m] - b[m]
        if m.endswith("_ppm"):
            assert abs(diff - int(r["diff_ppm"])) <= 1
        else:
            assert diff == h - l and round(1e6 * diff / a["n"]) == int(r["diff_ppm"])
    rms = read("rms")
    assert len(rms) == 9
    for r in rms:
        a, b = [scores[r["group"], r[f]] for f in ("arm", "control")]
        assert int(r["higher"]) + int(r["lower"]) <= a["n"] == int(r["n"])
        assert abs(a["rms_um"] - b["rms_um"] - int(r["diff_um"])) <= 1
        if r["lo_um"] != "none":
            assert int(r["lo_um"]) <= int(r["hi_um"])
