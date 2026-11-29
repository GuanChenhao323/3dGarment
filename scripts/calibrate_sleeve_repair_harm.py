"""Calibrate whole-garment repair harm, then test the frozen policy on other designs."""

import argparse
import json
from pathlib import Path

from scipy.stats import beta

from evaluate_contextual_seam_lengths import selected_rows
from learn_paired_panel_repairs import load
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from repair_localized_sleeves import ARMS, evaluate_case
from transfer_sleeve_witnesses import held_out_models


def candidates():
    result = {}
    for name in (
        "original",
        "same_sleeve",
        "other_three",
        "mixture",
        "withheld_mixture",
    ):
        grid = (
            (0.0, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
            if "mixture" in name
            else (3, 4.5, 6, 9, 12, 18, 27)
        )
        for i, cut in enumerate(grid):
            result[f"{name}_cut_{i}"] = (name, cut)
    return result


def statistics(garments, arm):
    out = dict(
        designs=len(garments), harm=0, seam_harm=0, untouched_harm=0, clean_harm=0
    )
    views = {
        v: dict(damaged=0, broken=0, recovered=0, strict_any=0, strict_all=0, lost=0)
        for v in ("sparse", "broad")
    }
    for triplet in garments.values():
        if set(triplet) != {"clean", "sparse", "broad"}:
            raise ValueError("Incomplete design triplet")
        moves = [r["arms"][arm] for r in triplet.values()]
        seam = any(m["lost"] for m in moves)
        boundary = any(m["untouched_over_1mm"] for m in moves)
        clean = triplet["clean"]["arms"][arm]
        clean_ok = not clean["lost"] and not clean["untouched_over_1mm"]
        out["harm"] += int(seam or boundary)
        out["seam_harm"] += int(seam)
        out["untouched_harm"] += int(boundary)
        out["clean_harm"] += int(not clean_ok)
        for view, c in views.items():
            r = triplet[view]
            b = r["broken"]
            m = r["arms"][arm]
            n = len(m["recovered"])
            ok = clean_ok and not m["lost"] and not m["untouched_over_1mm"]
            c["broken"] += b
            c["damaged"] += int(bool(b))
            c["recovered"] += n
            c["lost"] += m["lost"]
            c["strict_any"] += int(bool(n) and ok)
            c["strict_all"] += int(bool(b) and n == b and ok)
    return dict(**out, views=views)


def select_policy(stats, grid):
    count = len(grid)
    bounds = {}
    for arm in grid:
        n, k = stats[arm]["designs"], stats[arm]["harm"]
        bounds[arm] = float(beta.ppf(1 - 0.05 / count, k + 1, n - k)) if k < n else 1.0
    selected = {}
    for budget in (0.1, 0.05):
        selected[str(budget)] = {}
        for method in sorted({m for m, _ in grid.values()}):
            arms = [
                a for a, (m, c) in grid.items() if m == method and bounds[a] <= budget
            ]

            def utility(a):
                v = stats[a]["views"].values()
                return tuple(
                    sum(x[key] for x in v)
                    for key in ("strict_all", "strict_any", "recovered")
                ) + (-stats[a]["harm"], grid[a][1])

            selected[str(budget)][method] = (
                max(arms, key=utility) if arms else "untreated"
            )
    return {"upper_bounds": bounds, "selected": selected}


def run(a):
    root = a.detection
    reg = json.loads((root / "registration.json").read_text())
    study = json.loads((root / "results.json").read_text())
    if (
        reg["limit"] is not None
        or reg["fit"] != digest(a.fit)
        or reg["predictor"] != digest(a.archive / "paired.pt")
        or digest(root / "registration.json") != study["registration"]
        or reg["source"]
        != digest(Path(__file__).with_name("localize_sleeve_damage.py"))
        or reg["factor_source"]
        != digest(Path(__file__).with_name("fit_bilateral_sleeve_factors.py"))
    ):
        raise ValueError("Different detector")
    fit = json.loads(a.fit.read_text())
    weights, _ = load(a.weights)
    grid = candidates()
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "solver": digest(Path(__file__).with_name("repair_localized_sleeves.py")),
            "detector": digest(root / "results.json"),
            "weights": digest(a.weights),
            "grid": {k: list(v) for k, v in grid.items()},
            "limit": a.limit,
            "risk": "a previously valid seam fails or an initially unchanged boundary sample moves over 1 mm in any of the three views",
            "primary_budget": 0.1,
            "secondary_budget": 0.05,
            "family_error_rate": 0.05,
            "utility_order": [
                "strict_all",
                "strict_any",
                "recovered",
                "lower harm",
                "higher threshold",
            ],
        },
    )
    group = {}
    seen = set()
    for cohort in ("calibration", "test"):
        rows = [r for r in study["rows"] if r["cohort"] == cohort]
        ids = set(sorted({r["id"] for r in rows})[: a.limit])
        designs = {r["design"] for r in rows if r["id"] in ids}
        if designs & seen or len(designs) != len(ids):
            raise ValueError("Overlapping or repeated design")
        seen.update(designs)
        group[cohort] = {r["id"]: {} for r in rows if r["id"] in ids}
        clean = selected_rows(a.clean, None, ids)
        net = held_out_models(a.archive, a.training_clean, designs)["paired"]
        extra = grid
        if cohort == "test":
            frozen = json.loads((a.out / "calibration.json").read_text())
            extra = {
                k: grid[k]
                for methods in frozen["selected"].values()
                for k in methods.values()
                if k in grid
            }
        for view, src in (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)):
            data = clean if view == "clean" else selected_rows(src, None, ids)
            for score in rows:
                rid = score["id"]
                if rid not in ids or score["view"] != view:
                    continue
                stem = rid.split("__")[-1].split(":")[0]
                file = a.out / (cohort + "_" + stem + "_" + view + ".json")
                if not file.exists():
                    rec = evaluate_case(
                        data[rid],
                        clean[rid],
                        score,
                        study["thresholds"],
                        net,
                        weights,
                        fit,
                        extra,
                    )
                    record_json(file, rec)
                rec = json.loads(file.read_text())
                if (rec["id"], rec["view"]) != (rid, view):
                    raise ValueError("Mismatched cached trial")
                if a.compare_baseline and cohort == "test":
                    control = a.compare_baseline / (stem + "_" + view + ".json")
                    if control.exists():
                        old = json.loads(control.read_text())
                        if {**rec, "arms": {n: rec["arms"][n] for n in ARMS}} != old:
                            raise ValueError("Baseline replay changed")
                group[cohort][rid][view] = rec
        stats = {arm: statistics(group[cohort], arm) for arm in (*ARMS, *extra)}
        if cohort == "calibration":
            record_json(
                a.out / "calibration.json",
                {**select_policy(stats, grid), "outcomes": stats},
            )
        else:
            record_json(
                a.out / "test_summary.json",
                {
                    "calibration": digest(a.out / "calibration.json"),
                    "outcomes": stats,
                    "selected": frozen["selected"],
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "detection",
        "fit",
        "archive",
        "weights",
        "training-clean",
        "clean",
        "sparse",
        "broad",
        "out",
    ):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--compare-baseline", type=Path)
    run(p.parse_args())
