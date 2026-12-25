"""Check the consequence scores against prior readers and the registered gate."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k
                in (
                    "group",
                    "support",
                    "mode",
                    "bank",
                    "metric",
                    "against",
                    "arm",
                    "control",
                    "priority",
                    "kind",
                    "reader",
                    "map",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_seam_totals_and_prior_outcomes():
    s = read("consequence_scores")
    assert len(s) == 16
    for r in s:
        assert (
            r["correct"] + r["miss"] + r["reverse"] + r["plain"] + r["ease"]
            == r["matched"]
        )
        assert r["useful"] <= r["useful_n"] and r["removed"] <= r["extra"]
        assert r["amounts"] <= r["signed"] <= r["n"]
    c = {r["group"]: r for r in s if r["arm"] == "ce"}
    assert c["all"]["removed"] == 16 and c["all"]["useful"] == 66
    for r in read("paired_role_scores"):
        if r["arm"] == "ce" and r["group"] in c:
            assert c[r["group"]]["signed"] == r["sides"]
            assert c[r["group"]]["amounts"] == r["amounts"]
    for r in read("donor_transition_scores"):
        if r["reader"] == "cc" and r["group"] in c:
            for k in ("n", "geometry", "signed", "amounts", "unmatched"):
                assert c[r["group"]][k] == r[k]
    for r in read("donor_transition_false"):
        if r["group"] not in c:
            continue
        assert c[r["group"]]["ease" if r["kind"] == "ease" else "plain"] == r["ce"]
    t = read("role_transfer_totals")[0]
    for k in ("correct", "miss", "reverse"):
        assert c["all"][k] == t["ce_" + k]


def test_paired_totals_and_decision():
    s = {(r["group"], r["arm"]): r for r in read("consequence_scores")}
    pairs = read("consequence_pairs")
    assert (
        len({(r["group"], r["control"], r["metric"]) for r in pairs})
        == len(pairs)
        == 96
    )
    for r in pairs:
        g, m = r["group"], r["metric"]
        a, b = s[g, "local"], s[g, r["control"]]
        assert r["net"] == a[m] - b[m]
        assert r["delta_ppm"] == round(1e6 * r["net"] / a["n"])
        assert r["plans"] <= a["n"] and r["higher"] + r["lower"] <= a["n"]
        if m in ("geometry", "signed", "amounts"):
            assert r["net"] == r["higher"] - r["lower"]
    a = s["all", "local"]
    controls = [s["all", k] for k in ("ce", "flat", "permuted")]
    checks = {
        "ease": int(all(a["ease"] < b["ease"] for b in controls)),
        "ce": int(
            all(a[m] >= controls[0][m] for m in ("correct", "geometry", "amounts"))
        ),
        "signed": int(all(a["signed"] >= b["signed"] for b in controls)),
        "useful": int(a["useful"] >= 63),
    }
    assert read("consequence_gate") == [
        {**checks, "advance": int(all(checks.values()))}
    ]
    assert not all(checks.values())
