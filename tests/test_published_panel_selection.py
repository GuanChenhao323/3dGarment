"""Reconstruct selection outcomes and warnings from public counts only."""

import csv
from pathlib import Path

import pytest


def table(name, *labels):
    path = Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    with path.open(encoding="ascii", newline="") as f:
        raw = list(csv.DictReader(f))
    indexed = {
        tuple(r[k] for k in labels): {
            k: int(v) for k, v in r.items() if k not in labels
        }
        for r in raw
    }
    assert len(indexed) == len(raw)
    return indexed


@pytest.mark.parametrize(
    ("prefix", "choice", "size"), [("identity", "relative", 5), ("vote", "both", 7)]
)
def test_splits_and_changes(prefix, choice, size):
    s = table(prefix + "_scores", "support", "policy")
    f = table(prefix + "_flows", "support", "policy")
    e = table(prefix + "_effects", "support", "vs", "metric")
    old = table("strong_scores", "support", "arm")
    assert len(s) == len(f) == size * 5 and len(e) == (size - 1) * 12
    for (tag, k), z in s.items():
        a = old[tag, "no_ease"]
        t = f[tag, k]
        assert a["n"] == z["n"] == z["valid"] == t["n"]
        assert z["predicted"] == a["predicted"] == z["matched"] + z["unmatched"]
        if k in ("no_ease", "strong"):
            assert {key: z[key] for key in a} == old[tag, k]
        assert a["matched"] == t["stable"] + t["changed"] + t["lost"]
        assert z["matched"] == t["stable"] + t["changed"] + t["new"]
        assert t["stable"] == sum(
            t[field] for field in ("corrected", "introduced", "still_good", "still_bad")
        )
        assert z["clean"] - a["clean"] == sum(
            x for name, x in t.items() if name.startswith("gain_")
        ) - sum(x for name, x in t.items() if name.startswith("loss_"))
        if tag == "all":
            for field, v in z.items():
                if field not in ("iou_ppm", "f1_ppm", "motion_um", "max_um"):
                    assert v == s["selected", k][field] + s["remaining", k][field]
    for (tag, k, m), v in e.items():
        field = m + "_sum" if m.endswith("_ppm") else m
        diff = s[tag, choice][field] - s[tag, k][field]
        if field == m:
            assert v["higher"] - v["lower"] == diff
            diff *= 1000000
        assert abs(diff / v["n"] - v["delta_ppm"]) <= 0.500001


def test_blind_alert_budget():
    a = table("identity_auc", "event", "feature")
    s = table("identity_scores", "support", "policy")
    assert len(a) == 9
    for (event, k), z in a.items():
        assert (
            z["hit"] + z["false"]
            == z["flagged"]
            == s["all", k]["fallback"]
            == s["all", "relative"]["fallback"]
        )
        assert (
            z["hit"] + z["miss"] == z["events"] == (208 if event == "change" else 103)
        )
        assert z["pairs"] == z["events"] * (500 - z["events"])
        assert z["auc_ppm"] == round(500000 * z["twice_wins"] / z["pairs"])
        assert z["within_ppm"] == round(500000 * z["within_twice"] / z["within_pairs"])
        if k == "count":
            assert z["within_ppm"] == 500000


def test_vote_signs():
    t = table("vote_direction", "support", "policy")
    s = table("vote_scores", "support", "policy")
    assert len(t) == 25
    for (tag, k), r in t.items():
        groups = {
            name: sum(r[name + "_" + d] for d in ("old", "new", "skip"))
            for name in ("gain", "loss", "tie")
        }
        assert sum(groups.values()) == r["n"]
        assert sum(r[g + "_old"] for g in groups) == s[tag, k]["fallback"]
        assert r["net"] == r["win"] - r["loss"]
        assert r["called"] == r["win"] + r["loss"]
        if tag == "all":
            assert groups == {"gain": 103, "loss": 103, "tie": 294}
    for row in table("vote_availability", "support", "arm").values():
        assert row["invalid"] + row["unpaired"] + row["shifted"] == row["n"]


def test_oracle_drawing_bounds():
    m = table("contour_menu", "support", "menu")
    funnel = table("contour_funnel", "support")
    s = table("vote_scores", "support", "policy")
    old = table("covariance_scores", "support", "arm")
    assert len(m) == 50
    for (tag,), t in funnel.items():
        assert t["n"] == sum(
            t[k]
            for k in (
                "graph_miss",
                "matching",
                "cut",
                "length",
                "program",
                "own",
                "success",
            )
        )
        assert t["incidence"] == t["n"] - t["graph_miss"]
        q = m[tag, "seven"]
        assert t["success"] == q["together"]
        assert q["complete"] == t["incidence"] - t["matching"]
        assert q["safe"] == q["complete"] - t["cut"]
        assert q["clean"] == q["safe"] - t["length"]
        assert q["clean_rule"] == q["clean"] - t["program"]
        for arm in (
            "no_ease",
            "strong",
            "vote",
            "full",
            "equal",
            "diagonal",
            "prior",
            "isotropic",
        ):
            z = m[tag, arm]
            assert (
                z["exact_together"]
                <= z["together"]
                <= z["clean_rule"]
                <= min(z["recovered"], z["clean"])
            )
            assert all(n <= q[k] for k, n in z.items())
            if arm in ("no_ease", "strong", "vote"):
                raw = s[tag, "both" if arm == "vote" else arm]
                assert all(n <= m[tag, "two"][k] for k, n in z.items())
            elif (tag, arm) in old:
                raw = old[tag, arm]
            else:
                continue
            for k in ("valid", "complete", "safe", "clean", "own_pass"):
                assert z[k] == raw[k]
