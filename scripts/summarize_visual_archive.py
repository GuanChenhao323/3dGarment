"""Reproduce design-level contrasts for the original E0 image archive. Full denominator."""

import argparse
import csv
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, record_json
from summarize_visual_mates import interval, write

MODELS = (
    "raw",
    "equal",
    "blind_geometry",
    "blind_program",
    "visual_geometry",
    "visual_program",
    "declared",
)
COUNT = (
    "t2",
    "complete",
    "strict",
    "directed",
    "exact_directed",
    "matched",
    "correct",
    "gather",
    "gather_correct",
    "over",
    "fixed",
    "harmed",
    "moved",
    "solver_failed",
)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(scores, out, pilot):
    calls = rows(scores / "counts.csv")
    base = rows(Path("reports/generated_reach_453.csv"))
    topology = rows(Path("reports/generated_novelty_453.csv"))
    ranks = [*range(1, 13), 53, 291] if pilot else list(range(1, 454))
    tab = {(int(r["rank"]), r["method"]): r for r in calls}
    if len(tab) != len(calls) or set(tab) != {(i, m) for i in ranks for m in MODELS}:
        raise ValueError("Dropped row")
    for i in ranks:
        b = base[i - 1]
        for m in MODELS:
            r = tab[i, m]
            if r["status"] not in (
                "ok",
                "generation_rejected",
                "missing_reference",
                "no_match",
                "solver_failed",
            ):
                raise ValueError("Invalid status")
            if (
                r["status"] in ("generation_rejected", "missing_reference")
                and r["status"] != b["status"]
            ):
                raise ValueError("Different input status")
            if r["matched"] != b["matched"] or r["complete"] != b["complete"]:
                raise ValueError("Correspondence changed")
            if int(r["solver_failed"]):
                continue
            if int(b["over"]) - int(r["fixed"]) + int(r["harmed"]) != int(r["over"]):
                raise ValueError("Violation accounting")
            if int(r["strict"]) != int(r["t2"]) * int(b["complete"]) or int(
                r["directed"]
            ) != int(b["complete"]) * (int(r["over"]) == 0):
                raise ValueError("Success without full correspondence")
            if (
                int(r["directed"]) > int(b["ceiling"])
                or float(r["motion"] or 0) > 10.00001
            ):
                raise ValueError("Reachability violation")
            if int(r["exact_directed"]) != int(r["directed"]) * int(
                topology[i - 1]["same_exact"]
            ):
                raise ValueError("Topology changed")
    totals = []
    contrasts = []
    for label, cohort in (
        ("total", ranks),
        ("unseen", [i for i in ranks if not int(topology[i - 1]["exact"])]),
    ):
        if not cohort:
            continue
        for m in MODELS:
            group = [tab[i, m] for i in cohort]
            cds = [float(r["cd_mm"]) for r in group if r["cd_mm"]]
            totals.append(
                {
                    "support": label,
                    "method": m,
                    "n": len(cohort),
                    **{k: sum(int(r[k]) for r in group) for k in COUNT},
                    **{
                        k + "_ppm": round(np.mean([float(r[k]) for r in group]) * 1e6)
                        for k in ("iou", "f1")
                    },
                    "cd_n": len(cds),
                    "cd_um": round(np.mean(cds) * 1000) if cds else 0,
                    "max_um": round(1000 * max(float(r["motion"] or 0) for r in group)),
                }
            )
        keys = [
            (m, k)
            for m in MODELS
            if m != "visual_program"
            for k in ("t2", "directed", "strict", "exact_directed", "iou", "f1")
        ]
        delta = np.array(
            [
                [
                    float(tab[i, "visual_program"][k]) - float(tab[i, m][k])
                    for m, k in keys
                ]
                for i in cohort
            ]
        )
        for (m, k), values, bounds in zip(keys, delta.T, interval(delta), strict=True):
            contrasts.append(
                {
                    "support": label,
                    "baseline": m,
                    "metric": k,
                    "n": len(cohort),
                    "gain": int(sum(values > 0)),
                    "loss": int(sum(values < 0)),
                    **dict(
                        zip(
                            ("delta_ppm", "lo_ppm", "hi_ppm"),
                            map(int, bounds),
                            strict=True,
                        )
                    ),
                }
            )
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "scores": digest(scores / "counts.csv"),
            "solver": digest(scores / "protocol.json"),
            "draws": 10000,
            "seed": 1212,
        },
    )
    write(out / "summary.csv", totals)
    write(out / "contrasts.csv", contrasts)
    print("Reconciled", len(calls), "rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    summarize(**vars(p.parse_args()))
