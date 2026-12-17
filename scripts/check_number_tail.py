"""Replay extreme centroid-aligned distances, retaining all original failures."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output, reference

from sewable.eval.metrics import panel_iou_cd, panel_outline, polygon_centroid
from sewable.gen.stitch_program import compact


def panel_stats(q, name):
    v = panel_outline(q.panels[name])
    x, y = v.T
    area = abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2
    checks = {z[1] for z in failures(q, {name})}
    return {
        "extent_um": round(1000 * np.abs(v).max()),
        "centroid_um": round(1000 * np.abs(polygon_centroid(v)).max()),
        "area_ppm": round(1e6 * area / max(1.0, np.prod(np.ptp(v, axis=0)))),
        "crossing": int("self_intersection" in checks),
    }


def run(root, paired, refs, published):
    private(root)
    d = root / "number_grade"
    _, idx = inputs(d, "all", "grade_amount_selector")
    base, _ = inputs(root / "neutral_grade", "all", "grade_neutral_joint")
    if not (
        digest(d / "all/done.json")
        == "dce860903f04817f765b67d56ff65791e1df6c0644defbefb206679026e7e031"
        and base["paired"] == digest(paired / "paired.json")
        and base["refs"] == digest(refs)
    ):
        raise ValueError("Changed inputs")
    rows = [checked(d, idx, i) for i in range(1, 501)]
    out = []
    truth = cohort(paired, refs)
    for k in rows[0]["scores"]:
        vals = [r["scores"][k]["cd_um"] for r in rows]
        entry = {
            "method": k,
            "n": len(rows),
            "median_um": round(float(np.median(vals))),
            "over_metre": sum(v > 1000000 for v in vals),
            "max_um": max(vals),
        }
        r = rows[vals.index(max(vals))]
        i = r["rank"]

        def load(folder, r=r, i=i):
            name = f"case_{i:03d}.json"
            return checked(root / folder, {name: r["input"][folder]}, i)

        b = load("draw")
        p = parse_output(
            compact(b["drawings"][b["owners"]["joint"]]["free"]["drawing"]["geometry"]),
            "geometry",
        )[0]
        sol = (
            load("typed_transfer")["solutions"]["typed"]
            if k == "median"
            else load("number_projection")["solutions"][k]
        )
        q = restore(p, **sol["step"])
        gt, _ = reference(truth[i - 1])
        report = panel_iou_cd(q, gt)
        if round(1000 * report["cd_mm_mean"]) != entry["max_um"]:
            raise ValueError("Changed tail")
        worst = max(report["per_panel"], key=lambda a: a["cd_mm"])
        name = worst["pred"]
        out.append(
            {
                **entry,
                "peak_um": round(1000 * displacement(p, q)),
                "worst_panel_um": round(1000 * worst["cd_mm"]),
                "panels": report["n_matched"],
                **{"raw_" + t: v for t, v in panel_stats(p, name).items()},
                **panel_stats(q, name),
            }
        )
    data = render(out)
    if published and data != Path("reports/number_tail.csv").read_bytes():
        raise ValueError("Changed tail summary")
    print(data.decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
