import csv
from pathlib import Path

import pytest


def data(name):
    if name.startswith("allocation_"):
        name = "independent_allocation/" + name
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="utf8"
    ) as f:
        return [
            {k: int(x) if x.lstrip("-").isdigit() else x for k, x in r.items()}
            for r in csv.DictReader(f)
        ]


def group(name, tag):
    return {r["method"]: r for r in data(name + "_scores") if r["support"] == tag}


@pytest.mark.parametrize("study", ["construction", "allocation"])
def test_independent_changes(study):
    scores = group(study, "all")
    for p in data(study + "_pairs"):
        a, b = [scores[p[k]] for k in ("method", "control")]
        m = p["metric"]
        if m.endswith("_ppm"):
            m = m[:-4] + "_sum"
            assert abs(p["delta_ppm"] - (a[m] - b[m]) / 500) <= 0.50001
        else:
            assert p["delta_ppm"] == (a[m] - b[m]) * 2000
        assert p["groups"] == 325
    for row in data(study + "_maps"):
        s = group(study, row["support"])
        a, b = [s[row[k]] for k in ("method", "control")]
        assert row["gain"] - row["loss"] == a["joint"] - b["joint"]
        assert row["gain_same"] - row["loss_same"] == row["joint_a"] - row["joint_b"]
        if study == "allocation":
            assert row["won"] - row["lost"] == a["verified"] - b["verified"]
            for key in ("won", "lost"):
                assert row[key] == sum(
                    row[key + "_" + m]
                    for m in ("invalid", "assignment", "length", "cut", "rematch", "t2")
                )


@pytest.mark.parametrize(("tag", "n"), [("all", 500), ("unseen", 111)])
def test_execution_reuse(tag, n):
    a, b = group("construction", tag), group("allocation", tag)
    assert len(a) == 7 and len(b) == 6
    for k in ("early", "no_ease"):
        assert a[k] == b[k]
    for v in [*a.values(), *b.values()]:
        assert v["valid"] == v["n"] == n
        assert v["joint"] <= v["verified"] <= v["strict"] <= v["complete"]
        assert v["joint"] <= min(v["self_pass"], v["full_rule"])
        assert v["max_peak_um"] <= 10000


def test_menu_upper_bounds():
    choices = {(r["support"], r["menu"]): r for r in data("selection_choices")}
    menus = {
        "timing": {"early", "no_ease", "equal_start", "separate_start"},
        "ease": set(group("allocation", "all")),
    }
    menus["all"] = menus["timing"] | menus["ease"]
    assert len(menus["all"]) == 8
    for r in data("selection_bounds"):
        tag, m, k = r["support"], r["menu"], r["metric"]
        s = {**group("construction", tag), **group("allocation", tag)}
        c = choices[tag, m]
        assert r["no_ease"] == s["no_ease"][k]
        assert r["best_count"] == max(s[x][k] for x in menus[m]) == s[r["best"]][k]
        assert r["fallback"] == c[k]
        assert (
            r["common"]
            <= min(r["fallback"], r["no_ease"])
            <= max(r["best_count"], r["fallback"])
            <= r["union"]
            <= r["n"]
        )
        if k == "joint":
            assert r["no_ease"] <= r["fallback"]
            assert (
                r["union"] - r["fallback"] == c["same_available"] + c["different_only"]
            )
            if tag == m == "all":
                g = data("selection_gate")[0]
                assert g["gap_best"] == r["union"] - r["best_count"]
                assert g["gap_fallback"] == r["union"] - r["fallback"]
                assert g["consider"] == int(min(g["gap_best"], g["gap_fallback"]) >= 5)
