"""Read the published aggregates alone. Validate cross-seed and class counts, then print summaries."""

import csv
from itertools import product
from pathlib import Path

SEEDS = ("1212", "1213", "1214")
VIEWS = ("blind", "visual", "shift")
ARMS = ("geometry", "program")
STAGES = ("prior", "project", "factor", "oracle")
KINDS = ("all", "seam_equal", "ease", "gather")
SUPPORT = ("total", "seen", "unseen")


def load(path, keys):
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    data = {
        tuple(r[k] for k in keys): {k: int(v) for k, v in r.items() if k not in keys}
        for r in rows
    }
    if len(data) != len(rows):
        raise ValueError("Repeated row")
    return data


def check(folder):
    counts = load(
        folder / "visual_mate_summary_500.csv",
        ("support", "kind", "view", "arm", "seed", "stage"),
    )
    ci = load(
        folder / "visual_mate_contrasts_500.csv",
        ("support", "kind", "method", "baseline"),
    )
    if set(counts) != set(product(SUPPORT, KINDS, VIEWS, ARMS, SEEDS, STAGES)):
        raise ValueError("Missing aggregate")
    contrasts = {k[2:] for k in ci}
    if len(contrasts) != 11 or set(ci) != {
        (s, k, m, b) for s, k, (m, b) in product(SUPPORT, KINDS, contrasts)
    }:
        raise ValueError("Missing contrast")
    for (s, k, v, a, t, g), r in counts.items():
        if s == "total" and k == "all" and (r["n"] != 12022 or r["designs"] != 500):
            raise ValueError("Wrong denominator")
        if (
            not 0
            <= r["both"]
            <= min(r["valid"], r["hit"])
            <= max(r["valid"], r["hit"])
            <= r["n"]
        ):
            raise ValueError("Impossible score")
        if (
            not 0
            <= r["gather_close"]
            <= r["gather_match"]
            <= min(r["gather_pred"], r["gather_true"])
        ):
            raise ValueError("Impossible gather recall")
        if (
            g == "project"
            and r["both"] - counts[s, k, v, a, t, "prior"]["both"]
            != r["fix"] - r["harm"]
        ):
            raise ValueError("Wrong change")
        for name, z in r.items():
            if name in ("mae_um", "designs", "gather_abs_micro"):
                continue
            if k == "all" and z != sum(
                counts[s, i, v, a, t, g][name] for i in KINDS[1:]
            ):
                raise ValueError("Relation totals disagree")
            if s == "total" and z != sum(
                counts[i, k, v, a, t, g][name] for i in SUPPORT[1:]
            ):
                raise ValueError("Support totals disagree")
    for (s, k, m, b), r in ci.items():
        if (
            abs(sum(r[t] for t in SEEDS) / 3 - r["mean_ppm"]) > 1
            or r["lo_ppm"] > r["hi_ppm"]
        ):
            raise ValueError("Invalid seed mean or bounds")
        if (
            r["designs"]
            != counts[s, k, "visual", "program", SEEDS[0], "project"]["designs"]
        ):
            raise ValueError("Wrong contrast denominator")
    return counts, ci


def rates(counts, view, arm, stage):
    group = [counts["total", "all", view, arm, t, stage] for t in SEEDS]

    def ratio(k, d="n"):
        return sum(r[k] for r in group) / sum(r[d] for r in group)

    return {
        "class_and_side": ratio("class_ok"),
        "gather_precision": ratio("gather_match", "gather_pred"),
        "gather_recall": ratio("gather_match", "gather_true"),
        "within_0.05": ratio("gather_close", "gather_true"),
        "absolute_factor_error": ratio("gather_abs_micro", "gather_match") / 1e6,
        "length": ratio("hit"),
        "valid": ratio("valid"),
        "both": ratio("both"),
    }


if __name__ == "__main__":
    counts, ci = check(Path(__file__).resolve().parents[1] / "reports")
    for v, a in product(VIEWS, ARMS):
        print(v, a, {k: round(r, 5) for k, r in rates(counts, v, a, "project").items()})
    for (s, k, m, b), r in ci.items():
        if (
            k == "all"
            and s == "total"
            or (b == "visual_geometry_project" and s != "seen")
        ):
            print(
                s,
                k,
                m,
                b,
                *[round(r[key] / 10000, 4) for key in ("mean_ppm", "lo_ppm", "hi_ppm")],
            )
